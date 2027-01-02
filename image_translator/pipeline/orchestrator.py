"""PipelineOrchestrator: detect -> crop -> ocr -> translate -> [review] ->
restore -> typeset -> export.

Each stage is a plain callable (thread-agnostic; the UI runs it on a QThread).
Progress streams as :class:`StageResult` items. The review step is modeled as a
pause point: :meth:`run_pre_review` stops after translation and
:meth:`resume_post_review` continues with possibly-edited regions — review is
not a special-cased branch (``python-backend``).
"""

from __future__ import annotations

import logging
from collections.abc import Generator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..compute.backend import ComputeBackend
from ..config import ModelSelection
from ..errors import (
    ModelLoadError,
    PipelineError,
    ProviderUnavailableError,
    RegistryError,
    TranslationError,
)
from ..models.enums import RegionKind, Stage
from ..models.job import JobResult, TranslationJob
from ..models.regions import OCRResult, Page, TextRegion, TranslatedRegion, TranslationResult
from ..models.translation import GlossaryEntry, GlossaryHit
from ..rag.workspace import SeriesWorkspace
from ..registry.builtin import FALLBACK_RESTORER, detector_fallbacks, ocr_fallbacks
from ..registry.registry import ModelRegistry
from ..translation.orchestrator import OrchestratedTranslation, TranslationOrchestrator
from ..translation.page import PageItem
from ..typeset.engine import TypesetEngine, estimate_char_limit
from .cropper import CropConfig, build_ocr_crops, build_restoration_mask
from .export import export_image, output_path_for

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class StageResult:
    """One progress event emitted by the pipeline."""

    stage: str
    percent: int
    page_index: int
    message: str = ""
    region: TranslatedRegion | None = None


@dataclass(slots=True)
class JobState:
    """Mutable state carried across the review pause for one job."""

    job: TranslationJob
    models: ModelSelection
    pages: list[Page] = field(default_factory=list)
    result: JobResult | None = None


UNSURE_OCR = 0.9
"""Readings less certain than this are flagged for review.

On the 200 test pages that is 4.5 % of Inksight OCR's readings, and 79 % of those are wrong
(``docs/features/ocr.md``). MangaOCR reports no confidence, so its readings never are.
"""

# Ordered stage list used to compute progress percentages.
_STAGES = ["detect", "crop", "ocr", "translate", "restore", "typeset", "export"]


class PipelineOrchestrator:
    """Runs the full visual-translation pipeline for a job."""

    def __init__(self, *, registry: ModelRegistry, compute: ComputeBackend,
                 translation: TranslationOrchestrator,
                 workspace: SeriesWorkspace | None = None,
                 crop_config: CropConfig | None = None,
                 typeset_engine: TypesetEngine | None = None) -> None:
        self.registry = registry
        self.compute = compute
        self.translation = translation
        self.workspace = workspace
        self.crop_config = crop_config or CropConfig()
        self.typeset = typeset_engine or TypesetEngine()

    # --- top-level orchestration -----------------------------------------
    def create_state(self, job: TranslationJob, models: ModelSelection) -> JobState:
        """Initialize per-page state for a job (no heavy work yet)."""
        pages = [Page(index=i, image_path=Path(p))
                 for i, p in enumerate(job.image_paths)]
        return JobState(job=job, models=models, pages=pages)

    def run(self, job: TranslationJob, models: ModelSelection
            ) -> Iterator[StageResult]:
        """Run the entire pipeline without a review pause."""
        state = self.create_state(job, models)
        yield from self.run_pre_review(state)
        yield from self.resume_post_review(state)

    def run_pre_review(self, state: JobState) -> Iterator[StageResult]:
        """Run detect -> crop -> ocr -> translate, filling ``state.pages``."""
        detector = self._detector(state.models)
        ocr = self._ocr(state)
        crop_config = self._crop_config_for(ocr)
        total = len(state.pages)
        notice = self._download_notice(detector)
        if notice and state.pages:
            yield StageResult("detect", self._percent("detect", 0, total),
                              state.pages[0].index, notice)
        for page in state.pages:
            image = self._load_image(page.image_path)
            yield self._progress("detect", page.index, total, "Detecting text")
            page.regions, page.text_mask, detector = yield from self._detect(
                detector, image, page.index, total, state.models.detector)

            yield self._progress("crop", page.index, total, "Cropping regions")
            page.crops = build_ocr_crops(image, page.regions, crop_config)

            yield self._progress("ocr", page.index, total, "Recognizing text")
            page.translated = []
            ocr_by_region, ocr = yield from self._run_ocr(ocr, page, total,
                                                          state.models.ocr)

            yield self._progress("translate", page.index, total, "Translating")
            yield from self._translate_page(state.job, page, ocr_by_region, total)

    def resume_post_review(self, state: JobState) -> Iterator[StageResult]:
        """Run restore -> typeset -> export with the current region state."""
        restorer = self._restorer(state.models)
        total = len(state.pages)
        result = JobResult(job_id=state.job.job_id)
        notice = self._download_notice(restorer)
        if notice and state.pages:
            yield StageResult("restore", self._percent("restore", 0, total),
                              state.pages[0].index, notice)
        for page in state.pages:
            image = self._load_image(page.image_path)

            yield self._progress("restore", page.index, total, "Restoring background")
            mask = build_restoration_mask(image, self._regions_to_clear(page),
                                          page.text_mask)
            restored, restorer, note = self._inpaint(restorer, image, mask,
                                                     state.models.restorer)
            if note:
                yield StageResult("restore", self._percent("restore", page.index, total),
                                  page.index, note)

            yield self._progress("typeset", page.index, total, "Typesetting")
            if page is state.pages[0]:
                font_notice = self.typeset.missing_font_notice(
                    state.job.target_lang.value)
                if font_notice:
                    result.notices.append(font_notice)
                    yield StageResult("typeset",
                                      self._percent("typeset", page.index, total),
                                      page.index, font_notice)
            typeset = self.typeset.render_page(restored, image, page.translated)

            yield self._progress("export", page.index, total, "Exporting")
            out_path = output_path_for(Path(page.image_path), state.job.output_dir)
            export_image(typeset, out_path)
            result.output_paths.append(out_path)
            result.total_regions += len(page.translated)
            result.flagged_regions += sum(1 for t in page.translated if t.needs_review)
        if self.workspace is not None:
            result.pending_glossary = len(
                self.workspace.pending(state.job.target_lang))
        state.result = result

    # --- stage helpers ----------------------------------------------------
    def _translate_page(self, job: TranslationJob, page: Page,
                        ocr_by_region: dict[int, OCRResult], total: int
                        ) -> Iterator[StageResult]:
        """Translate all of a page's regions, then update the glossary.

        Dialogue goes to the translator as one page (one JSON call, plus the
        optional review pass); SFX regions keep their own short pass or stay
        untranslated. Results come back in the page's region order.
        """
        target = job.target_lang
        ocr_for = {region.id: ocr_by_region.get(region.id, OCRResult(text=""))
                   for region in page.regions}
        dialogue = [region for region in page.regions
                    if region.kind is not RegionKind.SFX]
        hits_by_region = {region.id: self._glossary_hits(ocr_for[region.id].text, target)
                          for region in dialogue}
        page_out = self._translate_dialogue(job, page, dialogue, ocr_for,
                                            hits_by_region)
        for region in page.regions:
            ocr_result = ocr_for[region.id]
            if region.kind is RegionKind.SFX:
                translated = self._translate_sfx(job, region, ocr_result)
            else:
                translated = self._to_translated(region, ocr_result, target,
                                                 page_out.get(region.id))
            # Sound effects that stay on the page need no check.
            if ocr_result.confidence < UNSURE_OCR and (
                    region.kind is not RegionKind.SFX or job.translate_sfx):
                translated = translated.flagged(
                    f"unsure_reading: {ocr_result.confidence:.0%} sure of the Japanese text")
            page.translated.append(translated)
            yield StageResult("translate", self._percent("translate", page.index, total),
                              page.index, "Translated region", region=translated)

    def _translate_dialogue(self, job: TranslationJob, page: Page,
                            dialogue: list[TextRegion],
                            ocr_for: dict[int, OCRResult],
                            hits_by_region: dict[int, tuple[GlossaryHit, ...]]
                            ) -> dict[int, OrchestratedTranslation | TranslationError]:
        """Run the page translator; on a provider error, map every region to it."""
        if not dialogue:
            return {}
        items = [PageItem(region_id=region.id, text=ocr_for[region.id].text,
                          char_limit=estimate_char_limit(region.bbox, region.orientation))
                 for region in dialogue]
        try:
            out = self.translation.translate_page(
                items, source_lang=job.source_lang, target_lang=job.target_lang,
                glossary_hits=_merge_hits(hits_by_region.values()),
                first_seen=f"job:{job.job_id} page:{page.index}")
        except TranslationError as exc:
            logger.warning("Translation failed for page %s: %s", page.index, exc)
            return dict.fromkeys((region.id for region in dialogue), exc)
        self._update_glossary(job, out.glossary)
        return dict(out.regions)

    def _translate_sfx(self, job: TranslationJob, region: TextRegion,
                       ocr_result: OCRResult) -> TranslatedRegion:
        """SFX: blank unless SFX translation is on, else one short pass."""
        target = job.target_lang
        if not job.translate_sfx:
            return TranslatedRegion(
                region=region, ocr=ocr_result,
                translation=TranslationResult(text=""), target_lang=target.value)
        try:
            out: OrchestratedTranslation | TranslationError = (
                self.translation.translate_sfx(ocr_result.text, target_lang=target))
        except TranslationError as exc:
            logger.warning("Translation failed for region %s: %s", region.id, exc)
            out = exc
        return self._to_translated(region, ocr_result, target, out)

    @staticmethod
    def _to_translated(region: TextRegion, ocr_result: OCRResult, target,
                       out: OrchestratedTranslation | TranslationError | None
                       ) -> TranslatedRegion:
        """Wrap a translator result (or error) as a :class:`TranslatedRegion`."""
        if out is None or isinstance(out, TranslationError):
            reason = (f"translation_error: {out}" if out is not None
                      else "translation_missing")
            return TranslatedRegion(
                region=region, ocr=ocr_result,
                translation=TranslationResult(text=""), target_lang=target.value,
                needs_review=True, review_reasons=(reason,))
        return TranslatedRegion(
            region=region, ocr=ocr_result,
            translation=TranslationResult(text=out.text, confidence=out.confidence,
                                          glossary_terms_used=out.glossary_terms_used),
            target_lang=target.value, needs_review=out.needs_review,
            review_reasons=out.review_reasons)

    def _glossary_hits(self, text: str, target) -> tuple[GlossaryHit, ...]:
        if self.workspace is None or not text.strip():
            return ()
        try:
            return tuple(self.workspace.lookup(text, target, n_results=3, min_score=0.3))
        except (ProviderUnavailableError, RuntimeError):
            logger.debug("Glossary lookup unavailable", exc_info=True)
            return ()

    def _update_glossary(self, job: TranslationJob,
                         entries: list[GlossaryEntry]) -> None:
        """Incremental per-page RAG write (confidence-gated by the workspace)."""
        if self.workspace is None:
            return
        for entry in entries:
            try:
                self.workspace.propose(entry, job.target_lang)
            except (ProviderUnavailableError, RuntimeError):
                logger.debug("Glossary write skipped", exc_info=True)

    def _crop_config_for(self, ocr) -> CropConfig:
        """Disable crop rotation for OCR engines that read vertical natively.

        Both real engines handle vertical text directly, so pre-rotating their crops would
        corrupt the reading; recognizers that only read horizontal text keep the
        vertical-rotate behaviour.
        """
        if getattr(ocr, "handles_vertical", False) and self.crop_config.vertical_rotate:
            from dataclasses import replace
            return replace(self.crop_config, vertical_rotate=False)
        return self.crop_config

    def _run_ocr(self, ocr, page: Page, total: int, selected_id: str
                 ) -> Generator[StageResult, None, tuple[dict[int, OCRResult], Any]]:
        """Recognize each crop on ``page``, trying the selected engine's fallbacks.

        Yields a user-visible note before a fallback runs.

        Returns:
            ``(results by region id, engine_to_reuse)``; later pages reuse the
            engine that worked.

        Raises:
            PipelineError: No engine could run.
        """
        fallbacks = [model_id for model_id in ocr_fallbacks(selected_id)
                     if (Stage.OCR, model_id) in self.registry]
        while True:
            try:
                return {crop.region_id: ocr.recognize(crop) for crop in page.crops}, ocr
            except (ProviderUnavailableError, ModelLoadError) as exc:
                if not fallbacks:
                    raise PipelineError(f"OCR unavailable: {exc}") from exc
                fallback_id = fallbacks.pop(0)
                note = (f"{self.registry.entry(Stage.OCR, selected_id).label} unavailable — "
                        f"using {self.registry.entry(Stage.OCR, fallback_id).label}.")
                logger.warning("%s (%s)", note, exc)
            yield StageResult("ocr", self._percent("ocr", page.index, total), page.index, note)
            ocr = self.registry.create(Stage.OCR, fallback_id, self.compute)

    @staticmethod
    def _download_notice(provider) -> str | None:
        """Return a provider's first-run download message (CTD, LaMa), if any."""
        notice = getattr(provider, "download_notice", None)
        return notice() if callable(notice) else None

    @staticmethod
    def _regions_to_clear(page: Page) -> list[TextRegion]:
        """Regions whose original text is erased: exactly those typeset over.

        A region with no translation (untranslated SFX, a failed translation,
        or text the user cleared in review) keeps its original text rather
        than being left as an empty bubble. Uses each translated region's own
        (possibly review-edited) box.
        """
        return [tr.region for tr in page.translated if tr.translation.text.strip()]

    @staticmethod
    def _run_detector(detector, image):
        """Return ``(regions, text_mask)``; the mask is None if unsupported."""
        with_mask = getattr(detector, "detect_with_mask", None)
        if callable(with_mask):
            return with_mask(image)
        return detector.detect(image), None

    def _detector_label(self, model_id: str) -> str:
        """The detector's name as shown to the user."""
        return self.registry.entry(Stage.DETECTION, model_id).label

    def _detect(self, detector, image, page_index: int, total: int, selected_id: str
                ) -> Generator[StageResult, None, tuple[list[TextRegion], Any, Any]]:
        """Detect, trying the selected model's fallbacks if it is unavailable.

        Yields a user-visible note (and the fallback's download message)
        before each fallback runs, instead of raising an error dialog.

        Returns:
            ``(regions, text_mask, detector_to_reuse)``. ``text_mask`` is the
            detector's pixel text mask, or None if it has none; later pages
            reuse the detector that worked.
        """
        try:
            return (*self._run_detector(detector, image), detector)
        except (ProviderUnavailableError, ModelLoadError) as exc:
            cause: Exception = exc
        failed_id = selected_id
        percent = self._percent("detect", page_index, total)
        for fallback_id in detector_fallbacks(selected_id):
            if (Stage.DETECTION, fallback_id) not in self.registry:
                continue
            fallback = self.registry.create(Stage.DETECTION, fallback_id, self.compute)
            note = (f"{self._detector_label(failed_id)} detector unavailable — "
                    f"using {self._detector_label(fallback_id)}.")
            logger.warning("%s (%s)", note, cause)
            yield StageResult("detect", percent, page_index, note)
            notice = self._download_notice(fallback)
            if notice:
                yield StageResult("detect", percent, page_index, notice)
            try:
                return (*self._run_detector(fallback, image), fallback)
            except (ProviderUnavailableError, ModelLoadError) as exc:
                cause, failed_id = exc, fallback_id
        raise PipelineError(
            f"Detection unavailable on page {page_index}: {cause}") from cause

    def _inpaint(self, restorer, image, mask, selected_id: str):
        """Inpaint, falling back to OpenCV inpainting if the model is unavailable."""
        try:
            return restorer.inpaint(image, mask), restorer, None
        except (ProviderUnavailableError, ModelLoadError) as exc:
            if selected_id == FALLBACK_RESTORER:
                raise PipelineError(f"Restoration unavailable: {exc}") from exc
            fallback = self._fallback(Stage.RESTORATION, FALLBACK_RESTORER, exc,
                                      "Restoration")
            note = (f"'{selected_id}' restorer unavailable — using the built-in "
                    "OpenCV inpainter (no weights).")
            logger.warning(note)
            return fallback.inpaint(image, mask), fallback, note

    def _fallback(self, stage: Stage, model_id: str, cause: Exception, label: str):
        """Create the registered weightless fallback for a stage, or re-raise."""
        try:
            return self.registry.create(stage, model_id, self.compute)
        except RegistryError as exc:
            raise PipelineError(f"{label} unavailable and no fallback registered: "
                                f"{cause}") from exc

    # --- model resolution -------------------------------------------------
    def _detector(self, models: ModelSelection):
        return self.registry.create(Stage.DETECTION, models.detector, self.compute)

    def _ocr(self, state: JobState):
        return self.registry.create(Stage.OCR, state.models.ocr, self.compute)

    def _restorer(self, models: ModelSelection):
        return self.registry.create(Stage.RESTORATION, models.restorer, self.compute)

    @staticmethod
    def _load_image(path: Path):
        from PIL import Image
        try:
            return Image.open(path).convert("RGB")
        except OSError as exc:
            raise PipelineError(f"Could not open image {path}") from exc

    @staticmethod
    def _percent(stage: str, page_index: int, total: int) -> int:
        stage_idx = _STAGES.index(stage)
        per_page = 1 / max(1, total)
        base = (page_index * per_page) + (stage_idx / len(_STAGES)) * per_page
        return min(100, int(base * 100))

    def _progress(self, stage: str, page_index: int, total: int, message: str
                  ) -> StageResult:
        return StageResult(stage, self._percent(stage, page_index, total),
                           page_index, message)


def _merge_hits(groups) -> tuple[GlossaryHit, ...]:
    """Union per-region glossary hits, one per entry, keeping the best score."""
    best: dict[tuple[str, str], GlossaryHit] = {}
    for hits in groups:
        for hit in hits:
            key = (hit.entry.source_text, hit.entry.target_text)
            if key not in best or hit.score > best[key].score:
                best[key] = hit
    return tuple(best.values())
