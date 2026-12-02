"""Package checked report, source snapshot, real Git history and tracking evidence."""
import hashlib
import json
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path.cwd()
    out = root / "deliverables/2026-12-03"
    out.mkdir(parents=True, exist_ok=True)
    pdf_name = "AIE683_Progress_Report_Umut_Eren_Keiyinci.pdf"
    zip_name = "AIE683_Progress_Report_Keiyinci_2026-12-03.zip"
    shutil.copy2(root / "paper/progress_report.pdf", out / pdf_name)
    for p in (root / "paper").glob("*.tex"):
        if p.name.startswith("compile_check"):
            continue
        text = p.read_text().replace("../outputs/figures/", "figures/")
        (out / p.name).write_text(text)
    shutil.copy2(root / "paper/references.bib", out / "references.bib")
    (out / "figures").mkdir(exist_ok=True)
    for p in (root / "outputs/figures").glob("*.pdf"):
        shutil.copy2(p, out / "figures" / p.name)
    code = out / "research_code"
    code.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        archive = temp / "source.tar"
        with archive.open("wb") as f:
            subprocess.run(["git", "archive", "--format=tar", "HEAD"], stdout=f, check=True)
        with tarfile.open(archive) as tar:
            tar.extractall(code, filter="data")
        backup = temp / "mlflow.db"
        with sqlite3.connect(root / "mlflow.db") as src, sqlite3.connect(backup) as dst:
            src.backup(dst)
        with zipfile.ZipFile(out / "mlflow_tracking.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.write(backup, "mlflow.db")
            for p in sorted((root / "outputs/mlartifacts").rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(root))
    bundle = out / "aie683_research.bundle"
    subprocess.run(["git", "bundle", "create", str(bundle), "--all"], check=True)
    subprocess.run(["git", "bundle", "verify", str(bundle)], check=True, capture_output=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (out / "README_TESLIM.md").write_text(f"""# AIE683 ilerleme raporu teslim paketi

Rapor: {pdf_name}. Beş sayfalık IEEE taslağı gerçek SciFact/NFCorpus deneylerine dayanır. Yazar: Umut Eren Keiyinci; ders: AIE683; öğretim üyesi: Dr. Hakan Emekci.

Durum: PDF, deneyler, kaynak kodu, testler ve yerel Git geçmişi hazırdır. Çevrim içi GitHub depo bağlantısı yayımlanamadı; bu, dersin açık kalan resmî teslim koşuludur. GitHub hesabı okunabildi fakat araç yeni depo oluşturamıyor; kullanılabilir hedef depo, kimliği doğrulanmış gh komutu ve çalışan tarayıcı yardımcısı bulunmadı. `research_code/PUBLISH.md` yayımlama komutlarını içerir. Raporda sahte bağlantı yoktur.

Kaynak anlık görüntüsü: `{commit}`. `aie683_research.bundle` gerçek commit geçmişidir. `git clone aie683_research.bundle calisma` ile açılabilir. `research_code/README.md` kurulum, veri indirme, deney ve rapor derleme komutlarını açıklar.

644 model-koşul değerlendirmesi ve bir rapor-artifact MLflow run'ı vardır. 48 test geçti. Bağımsız temiz çalıştırma 644 koşulun metriklerini, sıralama ve tahmin hash'lerini aynen üretti. 40.250 tahmin satırı kayıtlarla karşılaştırıldı. `research_code/outputs/results/verification.json` doğrulama kanıtıdır.

MLflow kayıtlarını açmak için `mlflow_tracking.zip` dosyasını `research_code/` içine çıkarın, o klasörde `uv run python scripts/relocate_tracking.py` çalıştırın ve README'deki yerel sunucu komutunu kullanın. Bu arşiv veri tabanını ve gerçek artifact'ları içerir; ham belge koleksiyonları pakete eklenmedi.

Bağımsız LaTeX derlemesi: bu klasörde `tectonic progress_report.tex`. Sayılar ve tablolar `generated_*.tex` dosyalarından, şekiller `figures/` klasöründen alınır.

Resmî portal tek ZIP ve en çok 100 MB kabul ediyor. Ana teslim arşivi `{zip_name}` dosyasıdır. GitHub bağlantısı yayımlandığında gerçek URL'yi rapora ekleyip PDF/ZIP'i yeniden derleyin. Üniversite portalına teslim yapılmadı. Teslimden önce raporun bulgularını ve gerçek AI-kullanım beyanını okuyun.

Son tarih: 3 Aralık 2026, 23.59 Türkiye saati. Resmî yönerge: https://github.com/hemekci/AIE683-Machine-Learning/blob/main/project/README.md
""")
    excluded = {zip_name, "delivery_verification.json", "SHA256SUMS.txt"}
    members = [p for p in sorted(out.rglob("*")) if p.is_file() and p.name not in excluded]
    sums = "\n".join(f"{sha(p)}  {p.relative_to(out)}" for p in members) + "\n"
    (out / "SHA256SUMS.txt").write_text(sums)
    with zipfile.ZipFile(out / zip_name, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in members + [out / "SHA256SUMS.txt"]:
            z.write(p, p.relative_to(out))
    with zipfile.ZipFile(out / zip_name) as z:
        assert z.testzip() is None
        entries = z.namelist()
        assert pdf_name in entries and "research_code/uv.lock" in entries
        assert "research_code/outputs/results/run_registry.csv" in entries
        assert not any(set(Path(p).parts) & {"data", ".venv", "cache", ".git"} for p in entries)
    verification = {"git_commit": commit, "pdf_sha256": sha(out / pdf_name),
                    "zip_sha256": sha(out / zip_name), "zip_bytes": (out / zip_name).stat().st_size,
                    "zip_members": len(entries), "zip_crc_check_passed": True,
                    "under_portal_100MB_limit": (out / zip_name).stat().st_size < 100_000_000,
                    "contains_raw_datasets": False, "remote_repository_published": False}
    (out / "delivery_verification.json").write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
