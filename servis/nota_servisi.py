"""Photo or PDF of a makam score in, MusicXML out: the HTTP service the Musiki Akademisi app calls.

    python -m servis.nota_servisi                 listens on 127.0.0.1:OMR_PORT (default 8765)

    POST /v1/omr            multipart: dosya (JPEG, PNG, WebP or PDF, at most 20 MB), tur (basili | el_yazisi,
                            optional; one model reads both, so it is only echoed back), sayfalar (optional, PDF
                            only: 1-based pages such as "1-3,5"; a bad range is 400 gecersiz_sayfalar)
                            ?kuyruk=1 queues the job and answers {"isId", "sayfaSayisi", "toplamSayfa"} at once;
                            jobs live in memory only, so a restart loses them (GET answers 404, the app sends again)
                            Besides the MusicXML the answer carries "porteler" (per staff: page, box on the page image,
                            first and last measure) and "sayfaResimleri" (per page: image size, DPI, scan or typeset)
                            and "baslikBilgisi": the title block read by OCR above the first staff of the first page
                            that has one (eserAdi, makam, form, usul, bestekar, gufte, yore, kaynak as printed, null
                            when not found; guven and kutu per field found, kutu in that page's pixels like the staff
                            boxes; sayfa); null, with a warning, when it could not be read, and null without one when
                            OMR_BASLIK_OKU=0. The same fields go into the MusicXML (<work-title>, <creator>,
                            <miscellaneous-field>).
                            "yanitSurumu" is the answer's format version (2); "cokSesli" is true when any system read
                            has more than one staff (staffs joined by a brace, a bracket or a common barline), so
                            the app can tell a score of several parts. Each "porteler" item then also says where the
                            staff went: "sistem" (1-based, shared by the staffs of a system), "parti" (0-based, the
                            order of P1, P2, ...), "partiPortesi" (1-based within the part, the MusicXML <staff>),
                            "okuyan" ("v24" or "temel": which model read it), "aeuDenetlenmeli" (true when the
                            base model read it: it does not know the AEU koma accidentals) and "ustSesKirpildi"
                            (true when the staff had chords or a second voice and only its top line was written)
    GET  /v1/omr/{isId}     {"durum": "isleniyor" | "tamam" | "hata" | "iptal", "islenenSayfa", "islenenPorte", ...}
    DELETE /v1/omr/{isId}   a running job stops before its next staff and stays as durum "iptal" (202); a finished
                            one is removed (200)
    POST /v1/sayfa-sayisi   multipart dosya -> {"sayfaSayisi"}
    GET  /v1/saglik         {"modelVersion": ...}

When OMR_ANAHTAR is set, the X-Omr-Anahtar header must equal it.

The reading is the thesis's final reader: the fine-tuned staff model (v20) with its decoding rules, the makam
resolver and the MusicXML writer. Staffs are found and cut as training/read_page.py does for the page exams.

Polyphony. The makam model has forgotten what its base model read: chords, a second voice, the bass and alto
clefs. Staffs found joined into a system (brace, bracket or a common barline) are each read alone, first by the
base model (run 331, OMR_TEMEL_MODEL); its reading is kept when it shows a chord, a second staff or a clef other than
the treble clef, otherwise the makam model reads the staff (the polyphony exam's hybrid reader, note F1 0.90).
Braces and brackets are told apart on the page (homr.staff_groups): a braced pair is one part of two staves, a
bracket a part group of one part per staff, every other staff a part (homr.score_parts). With OMR_COKSES_B=1
chords and second voices are written (<chord/>, <voice>, <backup>) and single staffs are read by both models too;
off (the default), every staff is written as its top line (at each onset the highest note) and a page of single
staffs is read exactly as before. The names printed left of a system become the parts' names (homr.part_names).

Octave clefs. The vocabulary has no treble clef with a small 8 under it (a tenor's) or over it, so the models read it
as clef_G2. On every staff whose reading starts with clef_G2 the 8 is looked for on the page (homr.octave_clef; over
the clef not on a system's top staff, where the measure number stands); where it is found the clef is written with
<clef-octave-change> and the staff's notes an octave lower (higher), and a warning names the staffs. A page without
an 8 is written exactly as before.

The app is not to show which open-source project the reader grew from, so the file's <software> is OMR_YAZILIM
and no response names it: by default two names, the application's and the model's ("Musiki Akademisi OMR;AEU-OMR",
Talha 24.10), each written as a <software> of its own.

Environment: OMR_MODEL (weights), OMR_TEMEL_MODEL (the base model's weights; without them every staff is read by
the makam model), OMR_COKSES_B=1 (chords and second voices), OMR_MODEL_SURUM (reported version), OMR_YAZILIM
(<software> names, separated by ";"), OMR_ANAHTAR, OMR_PORT, OMR_GPU_SEGMENTASYON=1 to run staff finding on the GPU,
OMR_TOPLU_PORTE (staffs read together), OMR_BASLIK_OKU=0 (the title block not read), OMR_BELLEK_BIRAK=1 (on Linux
the C allocator's free memory given back after each reading), OMR_VOLTA_ONAR=0 (endings written as read).
"""

import ctypes
import os
import re
import sys
import tempfile
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from concurrent.futures import Future
from fractions import Fraction

import cv2
import fitz
import torch
from fastapi import FastAPI, File, Form, Header, UploadFile
from fastapi.responses import JSONResponse

from homr import main as reader_main
from homr.autocrop import autocrop_box
from homr.baslik_okuyucu import prepare as prepare_header_reader
from homr.baslik_okuyucu import fold, read_header
from homr.key_mend import DIFFERS, MENDED, mend_signatures
from homr.main import ProcessingConfig, detect_staffs_in_image
from homr.lyrics import StaffLyrics, add_lyrics, lyric_bands, ocr_words, staff_lyrics, text_layer_words
from homr.makam_key import resolve_western_sounding
from homr.model import MultiStaff, Staff
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.octave_clef import mark_octave_clef
from homr.part_names import read_part_names
from homr.score_parts import (
    ScorePlan,
    StaffReading,
    SystemLayout,
    is_polyphonic,
    on_one_staff,
    plan_score,
    top_voice,
    write_score,
)
from homr.staff_groups import find_staff_groups
from homr.staff_parsing import prepare_staff_image
from homr.staff_regions import StaffRegions
from homr.tempo_reader import read_tempo_marks
from homr.usul_meter import bar_of, meter_of
from homr.volta_mend import mend_voltas
from homr.transformer.configs import Config
from homr.transformer.vocabulary import EncodedSymbol
from training.architecture.transformer.tromr_arch import load_model
from training.transformer.image_utils import ndarray_to_tensor, pad_to_3_dims

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# v24: v20's mix with 1,600 more refereed handwritten staffs (the thesis keeps v20, 111a84b)
MODEL_PATH = os.environ.get("OMR_MODEL", os.path.join(
    ROOT, "training", "architecture", "transformer", "pytorch_model_1-819bee2ae062dff09fd97af4dfae98dd1709ceb3.pth"))
MODEL_VERSION = os.environ.get("OMR_MODEL_SURUM", "v24+kurallar-2026-10-16")
# the model v24 was fine-tuned from (run 331): it reads chords, second voices and the clefs other than the treble
# clef, which the makam model has forgotten, but not the AEU accidentals
BASE_MODEL_PATH = os.environ.get("OMR_TEMEL_MODEL", os.path.join(
    ROOT, "training", "architecture", "transformer", "pytorch_model_331-e10346542968cc71fbcce0c0696f3ac963f11ae1.pth"))
# chords and second voices (<chord/>, <voice>, <backup>) written; off, every staff is written as its top line
COKSES_B = os.environ.get("OMR_COKSES_B") == "1"
# porteler[].okuyan: which model read a staff
MAKAM_READER, BASE_READER = "v24", "temel"
# the staffs of a page read together, at most this many at a time (each reads as it reads alone, bit for bit:
# training/architecture/transformer/exact_batch.py); 0 or 1: one at a time. With 4, 20 pages and 6 systems were
# read in 275 s (one at a time, 324 s), at a lower peak: 2.68 GB, 2.88 GB (CPU, 4 threads; servis/OKU_BENI.md).
STAFFS_TOGETHER = int(os.environ.get("OMR_TOPLU_PORTE", "0") or 0)
# 0: the title block is not read (baslikBilgisi null without a warning, no title, composer, lyricist, makam, form or
# usul in the MusicXML), for a library whose titles come from its catalogue: ~1 s less a work (servis/OKU_BENI.md)
READ_HEADER = os.environ.get("OMR_BASLIK_OKU", "1") != "0"
# 1: after each reading glibc's malloc_trim(0) gives the memory its arenas hold free back to the system (Linux only;
# elsewhere nothing). A batch process on Linux grew 1.6 -> 3.4 GB in ~25 works; the same reading levels off at ~2.9 GB
# on Windows over 40 different works, with Python's own memory flat: glibc keeps what the reading's threads freed
RELEASE_MEMORY = os.environ.get("OMR_BELLEK_BIRAK") == "1"
# 0: the endings are written as read. By default homr.volta_mend puts back an ending's missed start, leaves out a
# third ending that never closes (and the repeat before it) and a stray closing (servis/OKU_BENI.md)
MEND_VOLTAS = os.environ.get("OMR_VOLTA_ONAR", "1") != "0"
# 0: every staff keeps the key signature it was read with. By default homr.key_mend makes the staffs of a score of
# one part agree: where they were read with different signatures, each staff is scored again for the signatures of
# the others, and one whose own reading was a near thing takes theirs (servis/OKU_BENI.md)
MEND_SIGNATURES = os.environ.get("OMR_DONANIM_ONAR", "1") != "0"
# lyrics (homr/lyrics.py): the syllables under each staff written to its notes as <lyric>, from a PDF page's text
# layer or, on a picture, by OCR ("1"); "katman" takes them from the text layer only (no OCR); a score of several
# parts is left without. Off by default: the answer is as before
LYRICS = os.environ.get("OMR_SOZ_OKU", "")
READ_LYRICS = LYRICS in ("1", "katman")
# lyrics read by OCR are written only when there are enough of them and OCR was sure enough of them (the answer's
# heceSayisi and guven, of the staffs OCR read); below either no <lyric> is written (soz.yazilmadi 'esik_alti'). The
# app shows only the MusicXML's lyrics, so the threshold is the reader's (Musiki Akademisi, 18.11.2026). The text
# layer's lyrics are written as they are
OCR_MIN_SYLLABLES = 20
OCR_MIN_CONFIDENCE = 0.85
# no OCR for lyrics in a work whose title block names an instrumental form with this confidence (folded names)
INSTRUMENTAL_FORMS = {"pesrev", "sazsemaisi", "longa", "sirto"}
INSTRUMENTAL_FORM_CONFIDENCE = 0.9
SOFTWARE = [name.strip() for name in os.environ.get("OMR_YAZILIM", "Musiki Akademisi OMR;AEU-OMR").split(";")
            if name.strip()]
KEY = os.environ.get("OMR_ANAHTAR", "")
MAX_BYTES = 20 * 1024 * 1024
PAGE_WIDTH = 1920  # a pdf page is rendered at this width, as for the page exams
LOW_CONFIDENCE = 0.5
TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "application/pdf": ".pdf"}
XML_DECLARATION = '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
# the answer's format: 2 adds yanitSurumu and cokSesli (the app checks it before reading what version 2 adds)
ANSWER_VERSION = 2


def release_memory() -> None:
    """glibc's malloc_trim(0): the free memory of every arena back to the system. Nothing without glibc."""
    if not sys.platform.startswith("linux"):
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # no glibc (musl): nothing to give back this way
        pass


def _no_title(*_: object) -> Future:
    """The staff finder's own title guess is not made; the title block is read on its own (read_header)."""
    done: Future = Future()
    done.set_result("")
    return done


def page_count(path: str) -> int:
    if not path.endswith(".pdf"):
        return 1
    with fitz.open(path) as document:
        return document.page_count


def measures_off_meter(musicxml: str) -> list[int]:
    """Measures whose notes and rests do not add up to the time signature: a duration was misread. The first and
    last measure may be short (an upbeat and the measure that completes it), so they count only when too long. A
    long usul written with its bar ("28/4 (4/4)", homr.usul_meter) takes a measure of either length as whole."""
    root = ET.fromstring(musicxml)
    off: set[int] = set()
    for part in root.findall("./part"):  # every part on its own; a measure counts once
        measures = part.findall("measure")
        divisions, whole = 1, set()
        for index, measure in enumerate(measures):
            for attributes in measure.findall("attributes"):
                divisions = int(attributes.findtext("divisions") or divisions)
                time_signature = attributes.find("time")
                if time_signature is not None:
                    whole = {m for m in (meter_of(time_signature), bar_of(time_signature)) if m}
            if not whole or measure.find("attributes/measure-style/multiple-rest") is not None:
                continue
            voices: dict[str, int] = {}
            for note in measure.findall("note"):
                if note.find("chord") is None and note.find("grace") is None:
                    voice = note.findtext("voice") or "1"
                    voices[voice] = voices.get(voice, 0) + int(note.findtext("duration") or 0)
            length = Fraction(max(voices.values(), default=0), divisions * 4)
            edge = index in (0, len(measures) - 1)
            if length not in whole and (length > max(whole) or not edge):
                off.add(int(measure.get("number")))
    return sorted(off)


def scanned(page) -> bool:
    """Whether a PDF page is a scan: pictures cover most of it (a scan may come in strips) and it has hardly any
    vector drawing, where typeset notation has hundreds (staff lines, stems, beams)."""
    area = abs(page.rect)
    cover = sum(abs(fitz.Rect(info["bbox"]) & page.rect) for info in page.get_image_info()) / area
    return cover >= 0.5 and len(page.get_drawings()) < 50


def tempo_measures(found: list, staff_boxes: list[tuple[int, list[int]]],
                   staff_measures: list[tuple[int, int]]) -> list[dict]:
    """The measure each tempo mark starts: a mark near the start of its staff opens the staff's first measure,
    one further along the measure under it, counting the staff's measures as equally wide. One mark per measure,
    the surest."""
    chosen: dict[int, dict] = {}
    for staff, mark in found:
        if staff >= len(staff_measures):
            continue
        first, last = staff_measures[staff]
        if first > last:
            continue
        x0, _, x1, _ = staff_boxes[staff][1]
        along = (mark.box[0] - x0) / max(1, x1 - x0)
        count = last - first + 1
        measure = first if along < 0.2 else first + min(count - 1, int(along * count))
        entry = {"olcu": measure, "birim": mark.unit, "noktali": mark.dotted, "deger": mark.per_minute,
                 "aralik": list(mark.range) if mark.range else None, "guven": mark.confidence, "porte": staff + 1,
                 "sayfa": staff_boxes[staff][0], "kutu": [int(v) for v in mark.box]}
        if measure not in chosen or chosen[measure]["guven"] < mark.confidence:
            chosen[measure] = entry
    return [chosen[m] for m in sorted(chosen)]


class ReadError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class Cancelled(Exception):
    """A queued reading stopped by DELETE /v1/omr/{isId}."""


def parse_pages(spec: str | None, total: int) -> list[int]:
    """'1-3,5' -> [1, 2, 3, 5]: 1-based, sorted, each page once. Empty means every page."""
    if not spec or not spec.strip():
        return list(range(1, total + 1))
    chosen: set[int] = set()
    for part in spec.replace(" ", "").split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        first, last = (int(match.group(1)), int(match.group(2) or match.group(1))) if match else (0, 0)
        if not match or first < 1 or last < first or last > total:
            raise ReadError(400, "gecersiz_sayfalar",
                            f"Geçersiz sayfa aralığı: '{part}'. Biçim '1-3,5' gibi olmalı; dosyada {total} sayfa var.")
        chosen.update(range(first, last + 1))
    return sorted(chosen)


def load_base_model(path: str):  # noqa: ANN201  (a TrOMR)
    """The model the makam model was fine-tuned from (run 331), which still reads polyphony. Its checkpoint has no
    rows for the tokens added for makam notation (rhythm ids from 260, accidental ids from 7): loaded into the
    grown vocabulary they would be random, so they are masked and the model chooses only among the tokens it was
    trained on, as in the polyphony exam."""
    config = Config()
    config.filepaths.checkpoint = path
    model = load_model(config)
    model.eval_mode()
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    net = model.decoder.net
    with torch.no_grad():
        for name in ("to_logits_rhythm", "to_logits_lift", "to_logits_pitch", "to_logits_articulations",
                     "to_logits_position"):
            layer = getattr(net, name)
            rows = saved[f"decoder.net.{name}.weight"].shape[0]
            if rows < layer.weight.shape[0]:
                layer.weight[rows:] = 0
                layer.bias[rows:] = -1e4
    del saved
    return model


def split_unjoined_systems(systems: list[MultiStaff], groups: dict[int, list]) -> list[MultiStaff]:
    """On a page of mostly single staffs, a system of several staffs with neither brace nor bracket is taken for
    staffs that touched by chance (a long stem, a slur, a volta line): its staffs are read as single staffs."""
    joined = [system for system in systems if len(system.staffs) > 1]
    if len(systems) - len(joined) <= len(joined):
        return systems
    result: list[MultiStaff] = []
    for system in systems:
        if len(system.staffs) > 1 and not groups.get(id(system)):
            result.extend(MultiStaff([staff], []) for staff in system.staffs)
        else:
            result.append(system)
    return result


def lyrics_summary(record: list[dict], sources: set[str], left_out: str | None) -> dict:
    """The answer's 'soz' (with OMR_SOZ_OKU): where the lyrics came from and how much of them could be trusted.
    kaynak: 'katman' (a PDF's text layer), 'ocr', 'karma' (pages of both), null (none found); heceSayisi: syllables
    written to notes; bagsizHece: syllables read that no note took (not written); kitaSayisi: the most verses under
    a staff; sozluPorte: staffs with lyrics; ortalamaGuven: the syllables' mean recognition score (1 for the text
    layer); guven: ortalamaGuven times the share of syllables written, null without lyrics; yazilmadi: why lyrics
    found were not written ('cok_partili', 'sol_anahtari_degil', 'hata'; 'esik_alti' when the syllables OCR read
    fell below the threshold, the counts then those read; 'sozsuz_form' when OCR did not run for an instrumental
    form), else null."""
    written = [r for r in record if r["olcu"] is not None]
    unbound = len(record) - len(written)
    source = None if not sources else sources.pop() if len(sources) == 1 else "karma"
    mean = round(sum(r["guven"] for r in written) / len(written), 3) if written else None
    return {"kaynak": source if written or left_out else None, "heceSayisi": len(written), "bagsizHece": unbound,
            "kitaSayisi": max((r["kita"] for r in written), default=0),
            "sozluPorte": len({r["porte"] for r in written}), "ortalamaGuven": mean,
            "guven": round(mean * len(written) / len(record), 3) if written else None, "yazilmadi": left_out}


def ocr_lyrics_kept(record: list[dict], ocr_staffs: set[int]) -> bool:
    """Whether the syllables of the staffs OCR read (their numbers from 1) are to be written: at least
    OCR_MIN_SYLLABLES of them on notes and their guven (as lyrics_summary gives it) at least OCR_MIN_CONFIDENCE.
    True when OCR read none."""
    read = [r for r in record if r["porte"] in ocr_staffs]
    if not read:
        return True
    summary = lyrics_summary(read, {"ocr"}, None)
    return summary["heceSayisi"] >= OCR_MIN_SYLLABLES and (summary["guven"] or 0) >= OCR_MIN_CONFIDENCE


def instrumental_form(header: dict | None) -> bool:
    """Whether the title block (the answer's baslikBilgisi) names an instrumental form, read with at least
    INSTRUMENTAL_FORM_CONFIDENCE: then no OCR looks for lyrics. A form unread or uncertain leaves OCR to run."""
    form = (header or {}).get("form")
    confidence = ((header or {}).get("guven") or {}).get("form") or 0
    return bool(form) and fold(form) in INSTRUMENTAL_FORMS and confidence >= INSTRUMENTAL_FORM_CONFIDENCE


def numbered(numbers: list[int]) -> str:
    return ", ".join(map(str, numbers))


class Reader:
    """The models, loaded once; one reading at a time, since the GPU holds a single copy of each."""

    def __init__(self) -> None:
        reader_main.detect_title = _no_title
        config = Config()
        config.filepaths.checkpoint = MODEL_PATH
        self.model = load_model(config)
        self.model.eval_mode()
        self.device = next(self.model.parameters()).device
        # the base model reads the staffs of systems of several staffs (with OMR_COKSES_B every staff); without its
        # weights the makam model reads every staff, and the parts are written all the same
        self.base_model = load_base_model(BASE_MODEL_PATH) if os.path.exists(BASE_MODEL_PATH) else None
        if self.base_model is None:
            print(f"Temel model yok ({BASE_MODEL_PATH}); çok sesli porteler de makam modeliyle okunacak.",
                  file=sys.stderr)
        self.lock = threading.Lock()
        self.processing = ProcessingConfig(False, False, False, False, -1,
                                           os.environ.get("OMR_GPU_SEGMENTASYON") == "1")
        try:  # the title block's OCR loads now rather than in the first reading; a failure shows in that reading
            prepare_header_reader()
        except Exception:  # noqa: BLE001, S110
            pass

    @staticmethod
    def _title_block(first: tuple | None, warnings: list[str]) -> dict | None:
        """The title block above the first staff of the first page that has one, its boxes in that page's pixels
        (as the staff boxes) and the page's number. A failure leaves it out with a warning; the reading goes on."""
        if first is None:
            return None
        page_no, pixels, top = first
        try:
            return {**read_header(pixels, top).as_dict(), "sayfa": page_no}
        except Exception:  # noqa: BLE001
            warnings.append("Başlık bilgisi (eser adı, makam, usul, bestekâr) okunamadı.")
            return None

    def _page_image(self, path: str, scratch: str, page_no: int) -> tuple[str, float | None, str]:
        """The page as an image file, its resolution in DPI (a PDF page is rendered; a photo has none) and where it
        comes from: 'fotograf', 'tarama' (a PDF page that is a picture) or 'dijital' (a PDF page drawn as notation)."""
        if not path.endswith(".pdf"):
            return path, None, "fotograf"
        with fitz.open(path) as document:
            page = document[page_no - 1]
            zoom = PAGE_WIDTH / page.rect.width
            image = os.path.join(scratch, f"sayfa-{page_no}.png")
            page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).save(image)
            source = "tarama" if scanned(page) else "dijital"
        return image, round(72 * zoom, 2), source

    @staticmethod
    def _page_lyrics(path: str, page_no: int, dpi: float | None, source: str, gray_page,  # noqa: ANN001
                     boxes: list[tuple], ocr: bool = True) -> tuple[list[StaffLyrics], str | None]:
        """The lyric lines under each of a page's staffs: from the text layer of a PDF page drawn as notation
        ('dijital') when it has one with letters, otherwise by OCR in the staffs' lyric bands (not with
        OMR_SOZ_OKU=katman, nor when ocr is False). A scanned page's text layer (an OCR's, hidden under the picture)
        is not taken. A failure leaves the page's staffs without lyrics; the reading goes on. With the lyrics, where
        they came from: 'katman', 'ocr', or None when the page has none ('hata' when the step failed, 'atlandi'
        when OCR was due but not to run)."""
        try:
            words = text_layer_words(path, page_no, dpi / 72) if dpi and source == "dijital" else []
            kind = "katman"
            if not words and LYRICS == "1":
                if not ocr:
                    return [StaffLyrics() for _ in boxes], "atlandi"
                words = ocr_words(gray_page, lyric_bands(boxes, gray_page.shape[0]))
                kind = "ocr"
            lyrics = staff_lyrics(words, boxes, gray_page.shape[0])
            return lyrics, kind if any(staff.lines for staff in lyrics) else None
        except Exception:  # noqa: BLE001
            return [StaffLyrics() for _ in boxes], "hata"

    def _read_staff(self, tensor: torch.Tensor, polyphony_possible: bool) -> tuple[list[EncodedSymbol], str]:
        """A staff's symbols and which model read them. Where polyphony is possible the base model reads first, and
        its reading is taken when it shows what the makam model cannot read (score_parts.is_polyphonic: a chord, a
        second staff, a clef other than the treble clef); otherwise the makam model reads the staff, which knows
        the AEU accidentals."""
        if polyphony_possible and self.base_model is not None:
            with torch.no_grad():
                base = [s for s in self.base_model.generate(tensor.unsqueeze(0)) if not s.is_control_symbol()]
            if is_polyphonic(base):
                # its signs are Western (keySignature_N, #, b): the writer's makam resolver does not apply them
                return resolve_western_sounding(on_one_staff(base)), BASE_READER
        with torch.no_grad():
            symbols = self.model.generate(tensor.unsqueeze(0))
        return [s for s in symbols if not s.is_control_symbol()], MAKAM_READER

    def _read_staffs(self, staffs: list[tuple[torch.Tensor, bool]],
                     cancel: threading.Event | None) -> list[tuple[list[EncodedSymbol], str]]:
        """_read_staff for each of a page's staffs (its tensor, whether polyphony is possible), in their order.
        With STAFFS_TOGETHER above 1 a model reads them together, as many at a time, each as it reads it alone:
        the base model first those where polyphony is possible, then the makam model the rest. cancel, when set,
        stops the reading before the next staff, or the next staffs read together."""

        def cancelled() -> None:
            if cancel is not None and cancel.is_set():
                raise Cancelled

        if STAFFS_TOGETHER <= 1:
            results = []
            for tensor, polyphony_possible in staffs:
                cancelled()
                results.append(self._read_staff(tensor, polyphony_possible))
            return results

        def together(model, numbers: list[int]) -> Iterator[tuple[int, list[EncodedSymbol]]]:  # noqa: ANN001
            for first in range(0, len(numbers), STAFFS_TOGETHER):
                cancelled()
                chunk = numbers[first:first + STAFFS_TOGETHER]
                yield from zip(chunk, model.generate_batch([staffs[n][0].unsqueeze(0) for n in chunk]), strict=True)

        results: list[tuple[list[EncodedSymbol], str] | None] = [None] * len(staffs)
        base = [n for n, (_, possible) in enumerate(staffs) if possible and self.base_model is not None]
        makam = [n for n in range(len(staffs)) if n not in base]
        for n, symbols in together(self.base_model, base):
            symbols = [s for s in symbols if not s.is_control_symbol()]
            if is_polyphonic(symbols):
                results[n] = (resolve_western_sounding(on_one_staff(symbols)), BASE_READER)
            else:
                makam.append(n)
        for n, symbols in together(self.model, sorted(makam)):
            results[n] = ([s for s in symbols if not s.is_control_symbol()], MAKAM_READER)
        return results

    def read(self, path: str, pages: list[int] | None = None, progress=None,
             cancel: threading.Event | None = None) -> dict:
        """Read the given 1-based pages of a PDF (all when None; an image is page 1). progress(pages_done, staffs)
        is called after each page; cancel, when set, stops the reading before the next staff. With
        OMR_BELLEK_BIRAK=1 the C allocator then gives back the memory it holds free."""
        try:
            return self._read(path, pages, progress, cancel)
        finally:
            if RELEASE_MEMORY:
                release_memory()

    def _read(self, path: str, pages: list[int] | None, progress, cancel: threading.Event | None) -> dict:
        start = time.perf_counter()
        warnings: list[str] = []
        staffs = 0
        page_info: list[dict] = []
        staff_boxes: list[tuple[int, list[int]]] = []
        tempo_found: list[tuple[int, object]] = []  # (staff number from 0, TempoMark)
        header_page: tuple | None = None  # (page number, page image, top of its first staff)
        layouts: list[SystemLayout] = []  # every system read, in reading order
        readings: list[StaffReading] = []  # every staff read, in the order of staff_boxes
        read_by: list[str] = []  # the model that read each of them
        # each staff's image as the makam model read it (PNG), kept to score other signatures on it (key_mend)
        staff_images: list[object] = []
        octave_clefs: dict[int, list[int]] = {-1: [], 1: []}  # staff numbers (from 1) by their clef's 8: under, over
        heads: list[list[tuple[float, int]]] = []  # each staff's noteheads (x in the page's pixels, place on the staff)
        lyrics: list[StaffLyrics] = []  # each staff's lyric lines (with READ_LYRICS)
        lyric_sources: set[str] = set()  # where the pages' lyrics came from
        ocr_staffs: set[int] = set()  # the staffs (numbers from 1) whose lyrics OCR read
        ocr_skipped = False  # OCR did not run on a page for the instrumental form the title block names
        early_header: tuple | None = None  # with OCR lyrics: the title block read before them, and its warnings
        total = page_count(path)
        pages = pages or list(range(1, total + 1))
        with self.lock, tempfile.TemporaryDirectory() as scratch:
            for done, page_no in enumerate(pages):
                if cancel is not None and cancel.is_set():
                    raise Cancelled
                image, dpi, source = self._page_image(path, scratch, page_no)
                page_pixels = cv2.imread(image)
                where = f"{page_no}. sayfa" if total > 1 else "Sayfa"
                try:
                    # the staffs of a system stay apart, each read on its own: merged into one grand staff image,
                    # the makam model reads only its top line
                    multi_staffs, preprocessed, debug, _ = detect_staffs_in_image(image, self.processing,
                                                                                  merge_grand_staffs=False)
                except Exception:  # noqa: BLE001
                    warnings.append(f"{where}: porte bulunamadı.")
                    continue
                regions = StaffRegions(multi_staffs)
                systems = sorted(multi_staffs, key=lambda m: min(s.min_y for s in m.staffs))
                groups = {id(m): find_staff_groups(preprocessed, m) for m in systems if len(m.staffs) > 1}
                systems = split_unjoined_systems(systems, groups)
                system_of: dict[int, tuple[int, int]] = {}  # staff -> (system, place in it from the top)
                for system in systems:
                    for place, staff in enumerate(system.staffs):
                        system_of[id(staff)] = (len(layouts), place)
                    layout = SystemLayout(len(system.staffs), groups.get(id(system), []))
                    if layout.staffs > 1:
                        try:  # the names at the left margin become the parts' names; a name is not needed
                            layout.names = read_part_names(preprocessed, system, layout.slots())
                        except Exception:  # noqa: BLE001
                            layout.names = []
                    layouts.append(layout)
                # staffs are found on the page cropped to the paper and scaled; their boxes go back to the image
                height, width = page_pixels.shape[:2]
                box = autocrop_box(page_pixels) or (0, 0, width, height)
                scale_x, scale_y = box[2] / preprocessed.shape[1], box[3] / preprocessed.shape[0]
                page_info.append({"sayfa": page_no, "genislik": width, "yukseklik": height, "dpi": dpi,
                                  "kaynak": source})
                found = sorted((s for multi in systems for s in multi.staffs), key=lambda s: s.min_y)
                page_first = len(staff_boxes)
                cuts: list[tuple[Staff, torch.Tensor]] = []  # the page's staffs that could be cut, top to bottom
                cut_images = []  # their images, as read
                for number, staff in enumerate(found):
                    if cancel is not None and cancel.is_set():
                        raise Cancelled
                    try:
                        cut, _ = prepare_staff_image(debug, number, staff, preprocessed, regions)
                    except cv2.error:
                        warnings.append(f"{where}, {number + 1}. porte kesilemedi; atlandı.")
                        continue
                    gray = cut if cut.ndim == 2 else cv2.cvtColor(cut, cv2.COLOR_BGR2GRAY)
                    cuts.append((staff, pad_to_3_dims(ndarray_to_tensor(gray)).to(self.device)))
                    cut_images.append(gray)
                page_read = self._read_staffs([(tensor, layouts[system_of[id(staff)][0]].staffs > 1 or COKSES_B)
                                               for staff, tensor in cuts], cancel)
                for (staff, _), gray, (symbols, by) in zip(cuts, cut_images, page_read, strict=True):
                    system_no, place = system_of[id(staff)]
                    staff_images.append(cv2.imencode(".png", gray)[1]
                                        if MEND_SIGNATURES and by == MAKAM_READER else None)
                    try:  # a treble clef with a small 8 (a tenor's): the vocabulary has no octave clef. Over a
                        # system's top staff stands its first measure's number, where an 8 over the clef would be
                        symbols, octave = mark_octave_clef(symbols, preprocessed, staff, above=place > 0)
                    except Exception:  # noqa: BLE001
                        octave = 0
                    if octave:
                        octave_clefs[octave].append(len(staff_boxes) + 1)
                    readings.append(StaffReading(system_no, place, symbols))
                    read_by.append(by)
                    heads.append([(box[0] + note.center[0] * scale_x, note.position) for note in staff.get_notes()])
                    staff_boxes.append((page_no, [round(box[0] + staff.min_x * scale_x),
                                                  round(box[1] + staff.min_y * scale_y),
                                                  round(box[0] + staff.max_x * scale_x),
                                                  round(box[1] + staff.max_y * scale_y)]))
                    staffs += 1
                if header_page is None and len(staff_boxes) > page_first:
                    header_page = (page_no, page_pixels, min(b[1] for _, b in staff_boxes[page_first:]))
                    if READ_LYRICS and LYRICS == "1" and READ_HEADER:
                        # the title block now, before the page's lyrics: a form read surely as instrumental needs
                        # no OCR. Its warnings join the others where they always stood
                        early_warnings: list[str] = []
                        early_header = (self._title_block(header_page, early_warnings), early_warnings)
                gray_page = cv2.cvtColor(page_pixels, cv2.COLOR_BGR2GRAY)
                for mark in read_tempo_marks(gray_page, [tuple(b) for _, b in staff_boxes[page_first:]]):
                    tempo_found.append((page_first + mark.staff, mark))
                if READ_LYRICS:
                    skip_ocr = early_header is not None and instrumental_form(early_header[0])
                    page_lyrics, lyric_source = self._page_lyrics(path, page_no, dpi, source, gray_page,
                                                                  [tuple(b) for _, b in staff_boxes[page_first:]],
                                                                  ocr=not skip_ocr)
                    lyrics += page_lyrics
                    if lyric_source == "atlandi":
                        ocr_skipped = True
                    elif lyric_source:
                        lyric_sources.add(lyric_source)
                        if lyric_source == "ocr":
                            ocr_staffs.update(range(page_first + 1, page_first + len(page_lyrics) + 1))
                if progress is not None:
                    progress(done + 1, staffs)
            if not staffs:
                raise ReadError(422, "porte_bulunamadi",
                                "Görüntüde okunabilir porte bulunamadı. Sayfanın tamamı, düz ve net çekilmiş "
                                "olmalı.")
            if early_header is not None:
                header = early_header[0]
                warnings += early_header[1]
            else:
                header = self._title_block(header_page, warnings) if READ_HEADER else None
            polyphonic = any(layout.staffs > 1 or layout.groups for layout in layouts)
            base_read = [n for n, by in enumerate(read_by, 1) if by == BASE_READER]
            plan: ScorePlan | None = None
            reduced: list[int] = []
            if polyphonic or base_read:
                # parts by the systems' layouts and the staffs' clefs (to place a system of fewer staffs)
                clefs: list[list[str | None]] = [[None] * layout.staffs for layout in layouts]
                for reading in readings:
                    clef = next((s for s in reading.symbols if s.rhythm.startswith("clef_")), None)
                    # a tenor's octave clef is its own clef here: it places a system of fewer staffs by the tenor
                    clefs[reading.system][reading.staff] = None if clef is None else clef.rhythm + {
                        -1: "-8", 1: "+8"}.get(clef.clef_octave, "")
                plan = plan_score(layouts, clefs)
                if not COKSES_B:  # no chords and no second voices: every staff keeps its top line
                    for number, reading in enumerate(readings, 1):
                        reading.symbols, cut_down = top_voice(reading.symbols)
                        if cut_down:
                            reduced.append(number)

            signatures: list[tuple[int, str]] = []  # (staff number from 1, what key_mend found there)
            if MEND_SIGNATURES and plan is None:
                def score_signatures(staff: int, before: list[EncodedSymbol], candidates: list) -> list[float] | None:
                    if staff_images[staff] is None:
                        return None
                    try:
                        gray = cv2.imdecode(staff_images[staff], cv2.IMREAD_GRAYSCALE)
                        tensor = pad_to_3_dims(ndarray_to_tensor(gray)).to(self.device)
                        return self.model.score_signatures(tensor.unsqueeze(0), before, candidates)
                    except Exception:  # noqa: BLE001  (a staff that cannot be scored keeps its reading)
                        return None

                mended_staffs, signatures = mend_signatures([r.symbols for r in readings], score_signatures)
                for reading, symbols in zip(readings, mended_staffs, strict=True):
                    reading.symbols = symbols

            def write(tempo_marks: dict) -> tuple[str, dict[int, float], list[tuple[int, int]]]:
                confidence: dict[int, float] = {}
                staff_measures: list[tuple[int, int]] = []
                if plan is not None:
                    args = XmlGeneratorArguments(software=SOFTWARE, tempo_marks=tempo_marks, header=header,
                                                 split_rest_chords=True)
                    score = write_score(args, layouts, readings, plan)
                    return (XML_DECLARATION + score.musicxml, score.confidence,
                            [m if m is not None else (1, 0) for m in score.measures])
                args = XmlGeneratorArguments(software=SOFTWARE, measure_confidence=confidence,
                                             staff_measures=staff_measures, tempo_marks=tempo_marks, header=header)
                voice: list[EncodedSymbol] = []
                for reading in readings:
                    voice += reading.symbols + [EncodedSymbol("newline")]
                if MEND_VOLTAS:
                    voice, mended = mend_voltas(voice)
                    volta_mended[:] = mended
                # built as text, not written to a file: the library writes files in the system's code page, which
                # would garble the title block's Turkish letters on Windows
                return XML_DECLARATION + generate_xml(args, [voice], "").to_string(), confidence, staff_measures

            volta_mended: list[tuple[int, str]] = []
            musicxml, confidence, staff_measures = write({})
            tempos = tempo_measures(tempo_found, staff_boxes, staff_measures)
            if tempos:
                # the measures are known only once written: write again with the tempo marks in their measures
                # (a range with a plain hyphen)
                musicxml, confidence, staff_measures = write(
                    {t["olcu"]: (t["birim"], t["noktali"], t["deger"],
                                 "{}-{}".format(*t["aralik"]) if t["aralik"] else None) for t in tempos})
            self.lyrics_record = []
            lyrics_left_out = None  # why lyrics found were not written
            if READ_LYRICS and any(staff.lines for staff in lyrics):
                if plan is not None:
                    lyrics_left_out = "cok_partili"
                elif re.search(r"<sign>[FC]</sign>", musicxml):
                    lyrics_left_out = "sol_anahtari_degil"
                else:
                    bare = musicxml
                    boxes = [tuple(b) for _, b in staff_boxes]
                    try:
                        musicxml, self.lyrics_record = add_lyrics(musicxml, staff_measures, heads, lyrics, boxes)
                        if not ocr_lyrics_kept(self.lyrics_record, ocr_staffs):
                            kept = [StaffLyrics() if n in ocr_staffs else s for n, s in enumerate(lyrics, 1)]
                            if any(s.lines for s in kept):  # pages of the text layer keep their lyrics
                                musicxml, self.lyrics_record = add_lyrics(bare, staff_measures, heads, kept, boxes)
                                lyric_sources.discard("ocr")
                            else:  # nothing is written; the record stays, for the answer's counts
                                musicxml = bare
                                lyrics_left_out = "esik_alti"
                    except Exception:  # noqa: BLE001  (the reading stands without its lyrics)
                        musicxml, self.lyrics_record = bare, []
                        lyrics_left_out = "hata"
            if "hata" in lyric_sources and lyrics_left_out is None and not self.lyrics_record:
                lyrics_left_out = "hata"
            if ocr_skipped and lyrics_left_out is None and not self.lyrics_record:
                lyrics_left_out = "sozsuz_form"
        written = {int(n) for n in re.findall(r'<measure number="(\d+)"', musicxml)}
        measures = [{"olcu": n, "guven": round(c, 3)} for n, c in sorted(confidence.items()) if n in written]
        weak = sum(1 for m in measures if m["guven"] < LOW_CONFIDENCE)
        if weak:
            warnings.append(f"{weak} ölçüde okuma güveni düşük; bu ölçüler kontrol edilmeli.")
        off = measures_off_meter(musicxml)
        if off:
            warnings.append(f"Ölçü {', '.join(map(str, off))}: süreler ölçü işaretini tutmuyor; kontrol edilmeli.")
        started = sorted({staff for staff, what in volta_mended if what == "baslangic"})
        if started:
            warnings.append(f"Porte {numbered(started)}: bir voltanın başı okunamadı; parantezin bittiği ölçü volta "
                            "sayıldı. Volta daha uzunsa kontrol edilmeli.")
        third = sorted({staff for staff, what in volta_mended if what == "ucuncu"})
        if third:
            warnings.append(f"Porte {numbered(third)}: hiç kapanmayan bir 3. volta okundu; yazılmadı, 2. voltanın "
                            "sonundaki tekrar da kaldırıldı. Kontrol edilmeli.")
        signature_mended = sorted(staff for staff, what in signatures if what == MENDED)
        if signature_mended:
            warnings.append(f"Porte {numbered(signature_mended)}: donanım öteki portelerdekinden farklı okunmuştu ve "
                            "okuma kararsızdı; öteki portelerin donanımı yazıldı. Kontrol edilmeli.")
        signature_differs = sorted(staff for staff, what in signatures if what == DIFFERS)
        if signature_differs:
            warnings.append(f"Porte {numbered(signature_differs)}: donanım bir önceki portedekinden farklı okundu. "
                            "Eserde donanım değişmiyorsa bu portelerin donanımı kontrol edilmeli.")
        if base_read:
            warnings.append(f"Porte {numbered(base_read)}: çok sesli okuyucuyla okundu (akor, ikinci porte ya da sol "
                            "anahtarı dışında bir anahtar gördü). Bu okuyucu AEU arızalarını tanımaz; bu portelerin "
                            "arızaları kontrol edilmeli.")
        if reduced:
            warnings.append(f"Porte {numbered(reduced)}: akor ya da ikinci ses vardı; yalnız üst ses yazıldı.")
        if octave_clefs[-1]:
            warnings.append(f"Porte {numbered(octave_clefs[-1])}: sol anahtarının altında 8 var (tenor anahtarı); "
                            "notalar porte üzerinde göründüklerinden bir oktav pes yazıldı. Anahtar yanlış "
                            "görüldüyse bu portelerin oktavı kontrol edilmeli.")
        if octave_clefs[1]:
            warnings.append(f"Porte {numbered(octave_clefs[1])}: sol anahtarının üstünde 8 var; notalar porte "
                            "üzerinde göründüklerinden bir oktav tiz yazıldı. Anahtar yanlış görüldüyse bu "
                            "portelerin oktavı kontrol edilmeli.")
        staff_list = []
        cut = set(reduced)
        signature_state = dict(signatures)
        for number, ((page_no, box), (first, last)) in enumerate(zip(staff_boxes, staff_measures, strict=False), 1):
            measured = first <= last
            reading, by = readings[number - 1], read_by[number - 1]
            part, part_staff = plan.placement[reading.system][reading.staff] if plan is not None else (0, 1)
            staff_list.append({"porte": number, "sayfa": page_no, "kutu": box,
                               "olcuBas": first if measured else None, "olcuSon": last if measured else None,
                               "sistem": reading.system + 1, "parti": part, "partiPortesi": part_staff,
                               "okuyan": by, "aeuDenetlenmeli": by == BASE_READER,
                               # key_mend: "duzeltildi" the staff was given the signature of the others,
                               # "uyusmuyor" it keeps one other than the staff before; None otherwise
                               "donanim": signature_state.get(number),
                               # chords or a second voice were cut down to the top line (OMR_COKSES_B off): a
                               # correction of this staff shows the top line only, so it is no full label
                               "ustSesKirpildi": number in cut})
        answer_extra = {"soz": lyrics_summary(self.lyrics_record, lyric_sources - {"hata"}, lyrics_left_out)}             if READ_LYRICS else {}
        return {"musicxml": musicxml, "modelVersion": MODEL_VERSION, "olcuGuven": measures, "uyarilar": warnings,
                "sureyiTutmayanOlculer": off,
                "porteSayisi": staffs, "sayfaSayisi": len(pages), "toplamSayfa": total, "sayfalar": pages,
                "porteler": staff_list, "sayfaResimleri": page_info, "tempolar": tempos, "baslikBilgisi": header,
                "sureMs": round((time.perf_counter() - start) * 1000), "yanitSurumu": ANSWER_VERSION,
                "cokSesli": polyphonic, **answer_extra}


app = FastAPI(title="Nota okuma servisi", docs_url=None, redoc_url=None, openapi_url=None)
reader: Reader | None = None
jobs: dict[str, dict] = {}
cancels: dict[str, threading.Event] = {}


def _reader() -> Reader:
    global reader  # noqa: PLW0603
    if reader is None:
        reader = Reader()
    return reader


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"hata": code, "mesaj": message})


@app.on_event("startup")
def _load() -> None:
    _reader()


@app.get("/v1/saglik")
def health() -> dict:
    return {"modelVersion": MODEL_VERSION, "cihaz": str(_reader().device)}


def _run(path: str, kind: str | None, pages: list[int], progress=None, cancel=None) -> dict:
    try:
        result = _reader().read(path, pages, progress, cancel)
        if kind:
            result["tur"] = kind
        return result
    finally:
        os.remove(path)


async def _upload(dosya: UploadFile) -> tuple[str, JSONResponse | None]:
    """Check and store an upload; returns its temporary path, or an error response."""
    suffix = TYPES.get((dosya.content_type or "").lower())
    if suffix is None:
        return "", _error(415, "desteklenmeyen_dosya", "Yalnız JPEG, PNG, WebP ya da PDF yüklenebilir.")
    data = await dosya.read()
    if len(data) > MAX_BYTES:
        return "", _error(413, "dosya_cok_buyuk", "Dosya 20 MB'tan büyük olamaz.")
    if not data:
        return "", _error(400, "bos_dosya", "Dosya boş.")
    handle, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(handle, "wb") as target:
        target.write(data)
    try:
        page_count(path)
    except Exception:  # noqa: BLE001
        os.remove(path)
        return "", _error(415, "desteklenmeyen_dosya", "PDF açılamadı.")
    return path, None


@app.post("/v1/sayfa-sayisi")
async def count_pages(dosya: UploadFile = File(...), x_omr_anahtar: str | None = Header(None)) -> JSONResponse:
    if KEY and x_omr_anahtar != KEY:
        return _error(401, "yetkisiz", "Geçersiz ya da eksik X-Omr-Anahtar.")
    path, error = await _upload(dosya)
    if error is not None:
        return error
    try:
        return JSONResponse(content={"sayfaSayisi": page_count(path)})
    finally:
        os.remove(path)


@app.post("/v1/omr")
async def read_score(
    dosya: UploadFile = File(...),
    tur: str | None = Form(None),
    sayfalar: str | None = Form(None),
    kuyruk: int = 0,
    x_omr_anahtar: str | None = Header(None),
) -> JSONResponse:
    if KEY and x_omr_anahtar != KEY:
        return _error(401, "yetkisiz", "Geçersiz ya da eksik X-Omr-Anahtar.")
    if tur not in (None, "", "basili", "el_yazisi"):
        return _error(400, "gecersiz_tur", "tur yalnız 'basili' ya da 'el_yazisi' olabilir.")
    path, error = await _upload(dosya)
    if error is not None:
        return error
    total = page_count(path)
    try:
        # a page range applies to PDFs only; an image is one page whatever is asked
        pages = parse_pages(sayfalar, total) if path.endswith(".pdf") else [1]
    except ReadError as error:
        os.remove(path)
        return _error(error.status, error.code, error.message)
    if kuyruk:
        job = uuid.uuid4().hex
        jobs[job] = {"durum": "isleniyor", "sayfaSayisi": len(pages), "toplamSayfa": total, "islenenSayfa": 0,
                     "islenenPorte": 0}
        cancels[job] = threading.Event()

        def progress(pages_done: int, staffs: int) -> None:
            jobs[job].update(islenenSayfa=pages_done, islenenPorte=staffs)

        def work() -> None:
            try:
                jobs[job] = {"durum": "tamam", **_run(path, tur, pages, progress, cancels[job])}
            except Cancelled:
                jobs[job] = {**jobs[job], "durum": "iptal"}
            except ReadError as error:
                jobs[job] = {"durum": "hata", "hata": error.code, "mesaj": error.message}
            except Exception:  # noqa: BLE001
                jobs[job] = {"durum": "hata", "hata": "ic_hata", "mesaj": "Okuma sırasında beklenmeyen bir hata oluştu."}
            finally:
                cancels.pop(job, None)

        threading.Thread(target=work, daemon=True).start()
        return JSONResponse(status_code=202, content={"isId": job, "sayfaSayisi": len(pages), "toplamSayfa": total})
    try:
        return JSONResponse(content=await _in_thread(path, tur, pages))
    except ReadError as error:
        return _error(error.status, error.code, error.message)
    except Exception:  # noqa: BLE001
        return _error(500, "ic_hata", "Okuma sırasında beklenmeyen bir hata oluştu.")


async def _in_thread(path: str, kind: str | None, pages: list[int]) -> dict:
    from starlette.concurrency import run_in_threadpool  # noqa: PLC0415

    return await run_in_threadpool(_run, path, kind, pages)


@app.get("/v1/omr/{job}")
def job_status(job: str, x_omr_anahtar: str | None = Header(None)) -> JSONResponse:
    if KEY and x_omr_anahtar != KEY:
        return _error(401, "yetkisiz", "Geçersiz ya da eksik X-Omr-Anahtar.")
    if job not in jobs:
        return _error(404, "is_bulunamadi", "Böyle bir iş yok.")
    return JSONResponse(content=jobs[job])


@app.delete("/v1/omr/{job}")
def cancel_job(job: str, x_omr_anahtar: str | None = Header(None)) -> JSONResponse:
    """A running job stops before its next staff and is kept as durum "iptal" (202); a finished, failed or cancelled
    job is removed (200)."""
    if KEY and x_omr_anahtar != KEY:
        return _error(401, "yetkisiz", "Geçersiz ya da eksik X-Omr-Anahtar.")
    if job not in jobs:
        return _error(404, "is_bulunamadi", "Böyle bir iş yok.")
    if job in cancels:
        cancels[job].set()
        return JSONResponse(status_code=202, content={"isId": job, "durum": "iptal ediliyor"})
    jobs.pop(job)
    return JSONResponse(content={"isId": job, "durum": "silindi"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("OMR_PORT", "8765")))
