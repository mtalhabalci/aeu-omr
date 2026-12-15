"""The LoRA run, start to end, as one job of the queue: train, then measure it beside the two networks of the table.

    python -m training.olcum.lora_kosu --drive /content/drive/MyDrive/homr_makam --imza "v12|v20|yalnizsymbtr"

The training is the frozen run's with LoRA matrices added (python -m training.transformer.train --fine --lora-rank R):
same list, same epochs, same batch. It writes to <drive>/lora_ag/<setting>/, a folder of its own for each setting
(rank, alpha, learning rate, epochs, data), so nothing of another run is overwritten:

    current_training/          the checkpoint of every epoch; a run that was cut goes on from the last whole one
    pytorch_model_<id>.pth     the finished model, LoRA merged in: a checkpoint like any other
    bitti.txt                  its name; a setting that has one is not trained again, only measured
    log_<stamp>.txt            what the training printed
    eval_temiz_<who>_gercek_<stamp>.txt, serbest_temiz_<who>_gercek_<stamp>.txt
                               the Mus2 exam of lora, of the whole network (the model of the paper) and of the frozen
                               network, on this machine: images as they are, decoding rules off, teacher forced and free

--olcme skips the measurements, --limit N is a short rehearsal (N staffs, no compiling).
"""

import argparse
import glob
import os
import signal
import subprocess
import sys
import time

TAM_AG = "pytorch_model_1-0c316068e46befaffac249cb8336f3304315b5f6.pth"  # the paper's model: whole network, same list
PARCALAR = ("model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json")
SINAV = "datasets/SymbTr-2.0.0/index_test.txt"
OLCUM_ORTAMI = {"HOMR_MEASURE_FIX": "0", "HOMR_NO_METER_FIX": "1"}

_cocuk: subprocess.Popen | None = None


def _dur(*_: object) -> None:
    """The queue stops a job by ending this process; the training under it must end with it."""
    if _cocuk and _cocuk.poll() is None:
        _cocuk.terminate()
    sys.exit(143)


def kos(komut: list[str], gunluk: str, ortam: dict[str, str] | None = None) -> int:
    """Runs a module of the repository; what it prints goes to the log file and to this job's output."""
    global _cocuk  # noqa: PLW0603
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", **(ortam or {}))
    print("\n$ " + " ".join(komut) + (f"   {ortam}" if ortam else ""), flush=True)
    with open(gunluk, "ab") as dosya:
        _cocuk = subprocess.Popen(komut, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert _cocuk.stdout is not None
        satir_basi = time.time()
        for parca in iter(lambda: _cocuk.stdout.read1(65536), b""):  # type: ignore[union-attr]
            dosya.write(parca)
            if time.time() - satir_basi > 30:  # Drive shows the log while the run goes on
                dosya.flush()
                satir_basi = time.time()
            sys.stdout.buffer.write(parca)
            sys.stdout.buffer.flush()
        kod = _cocuk.wait()
    _cocuk = None
    return kod


def tam_noktalar(egitim: str) -> list[str]:
    return [p for p in glob.glob(os.path.join(egitim, "checkpoint-*"))
            if all(os.path.exists(os.path.join(p, n)) for n in PARCALAR)]


def bul(*kaliplar: str) -> str:
    for kalip in kaliplar:
        bulunan = glob.glob(kalip)
        if bulunan:
            return max(bulunan, key=os.path.getmtime)
    return ""


def ozet(yol: str) -> str:
    """The lines of a measurement the table is read from."""
    try:
        metin = open(yol, encoding="utf-8", errors="replace").read()
    except OSError:
        return "   (cikti yok)"
    i = metin.rfind("=== everything right at once ===")
    return metin[i:].rstrip() if i >= 0 else metin[-1200:].rstrip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive", required=True, help="homr_makam on Drive.")
    parser.add_argument("--imza", default="", help="What the data is (archives and list), part of the setting.")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epok", type=int, default=11)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--olcme", action="store_true")
    options = parser.parse_args()
    signal.signal(signal.SIGTERM, _dur)

    import torch

    assert torch.cuda.is_available(), "GPU yok"
    kart = torch.cuda.get_device_name(0)
    # A card older than Ampere says it has bf16 and cannot do a bf16 convolution; the recipe of the table is bf16.
    assert torch.cuda.get_device_capability(0)[0] >= 8 or options.limit, f"{kart}: bf16 yok, A100 / G4 / L4 sec"

    ayar = f"r{options.rank}_a{options.alpha:g}_lr{options.lr:g}_e{options.epok}"
    if options.limit:
        ayar += f"_limit{options.limit}"
    imza = f"{options.imza}|lora|{ayar}"
    calisma = os.path.join(options.drive, "lora_ag", ayar)
    egitim = os.path.join(calisma, "current_training")
    isaret, bitti = os.path.join(calisma, "veri.txt"), os.path.join(calisma, "bitti.txt")
    os.makedirs(egitim, exist_ok=True)
    damga = time.strftime("%m%d-%H%M")
    print(f"kart   : {kart}\nayar   : {imza}\nklasor : {calisma}\ndamga  : {damga}", flush=True)

    if os.path.exists(isaret) and open(isaret, encoding="utf-8").read().strip() != imza:
        sys.exit(f"{calisma} baska bir veriyle baslamis ({open(isaret, encoding='utf-8').read().strip()}); "
                 "ustune yazilmaz")
    with open(isaret, "w", encoding="utf-8") as dosya:
        dosya.write(imza)

    model = ""
    if os.path.exists(bitti):
        model = os.path.join(calisma, open(bitti, encoding="utf-8").read().strip())
        model = model if os.path.exists(model) else ""
    if model:
        print("Bu ayar egitilmis, yalniz olculecek:", model, flush=True)
    else:
        noktalar = tam_noktalar(egitim)
        komut = [sys.executable, "-m", "training.transformer.train", "--fine", "--lora-rank", str(options.rank),
                 "--lora-alpha", f"{options.alpha:g}", "--lr", f"{options.lr:g}", "--epochs", str(options.epok),
                 "--work-dir", calisma]
        if options.limit:
            komut += ["--limit", str(options.limit)]
        if noktalar:
            son = os.path.basename(max(noktalar, key=lambda p: os.path.getmtime(os.path.join(p, "trainer_state.json"))))
            print("Yarim kalan egitim bulundu, suradan suruyor:", son, flush=True)
            komut += ["--resume", son]
        onceki = set(glob.glob(os.path.join(calisma, "pytorch_model_*.pth")))
        basla = time.time()
        kod = kos(komut, os.path.join(calisma, f"log_{damga}.txt"))
        yeni = set(glob.glob(os.path.join(calisma, "pytorch_model_*.pth"))) - onceki
        print(f"\negitim {round((time.time() - basla) / 60)} dk surdu, cikis kodu {kod}", flush=True)
        if kod == 0 and not yeni:
            # The model of this commit was already there (written, and the run cut before bitti.txt): the training
            # module leaves it as it is. It is only ever written at the end of a training, so it is whole.
            yeni = onceki
        if kod != 0 or not yeni:
            sys.exit(f"Egitim model yazmadi (cikis kodu {kod}); log_{damga}.txt")
        model = max(yeni, key=os.path.getmtime)
        with open(bitti, "w", encoding="utf-8") as dosya:
            dosya.write(os.path.basename(model))
        print("Yeni model:", model, flush=True)

    if options.olcme:
        sys.exit(0)

    olculecek = [("lora", model)]
    tam = bul(os.path.join(options.drive, TAM_AG), os.path.join(options.drive, "1_modeller", TAM_AG))
    donuk = bul(os.path.join(options.drive, "dondurulmus_ag", "pytorch_model_*.pth"))
    for kim, yol in (("tam", tam), ("dondurulmus", donuk)):
        if yol:
            olculecek.append((kim, yol))
        else:
            print(f"UYARI: {kim} agin modeli Drive da yok, olculmuyor", flush=True)
    sinir = ["--limit", str(max(8, options.limit // 8))] if options.limit else []
    sonuc = 0
    for kim, yol in olculecek:
        for kip, ek in (("eval", []), ("serbest", ["--generate"])):
            cikti = os.path.join(calisma, f"{kip}_temiz_{kim}_gercek_{damga}.txt")
            print(f"\n--- {kim} ag, Mus2 sinavi, bozulmamis resim: "
                  f"{'serbest okuma' if ek else 'ogretmen destekli'} ---", flush=True)
            kod = kos([sys.executable, "-m", "training.evaluate_makam", "--checkpoint", yol, "--index", SINAV,
                       "--clean", *ek, *sinir], cikti, OLCUM_ORTAMI)
            sonuc = sonuc or kod
    print("\n" + "=" * 66 + "\nOZET (Mus2 sinavi, bozulmamis resim, kurallar kapali)\n" + "=" * 66)
    for kim, _ in olculecek:
        for kip in ("eval", "serbest"):
            print(f"\n### {kim} / {'ogretmen destekli' if kip == 'eval' else 'serbest okuma'}")
            print(ozet(os.path.join(calisma, f"{kip}_temiz_{kim}_gercek_{damga}.txt")))
    sys.exit(sonuc)
