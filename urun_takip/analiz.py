"""Bir videoyu baştan sona işleyen ana akış (04b not defterinin Adım 3'ü ile aynı mantık)."""
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import cekirdek as c
from .cizim import ciz, kanit_gorseli


def _ortusur(u, o):
    return o['temas'] is not None and u['bas_sn'] <= o['temas'][1] + 0.3 and u['bit_sn'] >= o['temas'][0] - 0.3


def _yakin(u, o):
    b = o['kutu']; w, h = b[2] - b[0], b[3] - b[1]
    return b[0] - w <= u['nokta'][0] <= b[2] + w and b[1] - h <= u['nokta'][1] <= b[3] + h


def olaylari_cikar(hiz, Hs, maskeler, kisiler_kare, fps):
    """Boşalan bölgeleri ve kol uzanmalarını olaylara (ÜRÜN ALINDI / İNCELEME) dönüştürür."""
    bolgeler, once, sonra, _ = c.bosalan_bolgeler(hiz, maskeler)
    uz = c.uzanmalar(kisiler_kare, Hs, fps)

    olaylar = []
    for b in bolgeler:
        s0, s1 = c.zaman_cizelgesi(hiz, b, once, sonra, maskeler)
        alinma, temas = c.temas_ve_alinma(s0, s1, fps)
        bilekler = c.bilek_temaslari(kisiler_kare, Hs, b, fps)
        kisi, olay, gerekce = c.karar(alinma, temas, bilekler)
        olaylar.append(dict(kutu=b, alinma_sn=alinma, temas=temas, kisi=kisi, olay=olay, gerekce=gerekce))

    # Zamanı örtüşen uzanma, iskeleti bölgede görülemeyen alma olayına kişi olarak atanır
    for o in olaylar:
        if o['olay'] == 'URUN ALINDI' and o['kisi'] is None:
            adaylar = [u for u in uz if _ortusur(u, o)]
            if adaylar:
                u = max(adaylar, key=lambda u: u['bit_sn'] - u['bas_sn'])
                o['kisi'] = u['kisi']
                o['gerekce'] += f"; kişi {u['kisi']} kolu {u['bas_sn']:.2f}–{u['bit_sn']:.2f} sn rafa uzanmış (zaman örtüşmesi)"
    # Kalıcı olmayan ve yakınında uzanma olmayan değişim gürültü sayılır (ışık / paralaks)
    olaylar = [o for o in olaylar
               if not (o['alinma_sn'] is None and o['temas'] is None and not any(_yakin(u, o) for u in uz))]
    # Hiçbir olayla açıklanamayan uzanma -> İNCELEME
    for u in uz:
        if any(_ortusur(u, o) or _yakin(u, o) for o in olaylar if o['olay'] == 'URUN ALINDI'):
            continue
        x, y = u['nokta']
        olaylar.append(dict(kutu=np.array([x - 40, y - 40, x + 40, y + 40]), alinma_sn=None,
                            temas=(u['bas_sn'], u['bit_sn']), kisi=u['kisi'], olay='INCELEME',
                            gerekce=(f"kişi {u['kisi']} {u['bas_sn']:.2f}–{u['bit_sn']:.2f} sn rafa uzandı ama rafta "
                                     f"kalıcı değişim görülmedi (arkada aynı ürün olabilir / video uzanma sırasında "
                                     f"başlamış olabilir)")))
    # Aynı uzanmayı açıklayan "kalıcı değil" bölgesi ile uzanma İNCELEME'si tek olaya indirilir
    var_uzanma = any(p['olay'] == 'INCELEME' and p['temas'] is not None for p in olaylar)
    olaylar = [o for o in olaylar
               if not (o['olay'] == 'INCELEME' and o['alinma_sn'] is None and o['temas'] is None and var_uzanma)]
    return olaylar, once, sonra


def _videoya_yaz(kareler, yol, fps):
    h, w = kareler[0].shape[:2]
    with tempfile.TemporaryDirectory() as td:
        gecici = str(Path(td) / 'gecici.mp4')
        yaz = cv2.VideoWriter(gecici, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        for k in kareler:
            yaz.write(k)
        yaz.release()
        if shutil.which('ffmpeg'):   # tarayıcıda oynatılabilsin diye H.264'e çevir
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', gecici, '-vcodec', 'libx264',
                            '-preset', 'veryfast', '-crf', '26', '-pix_fmt', 'yuv420p', str(yol)], check=False)
        if not Path(yol).exists():
            shutil.copy(gecici, yol)


def analiz_et(video, cikti, seg, pose_model='yolo11n-pose.pt', video_kaydet=True, log=print):
    """Bir videoyu işler; kanıt görsellerini, işaretli videoyu yazar ve sonuç satırlarını döndürür."""
    from ultralytics import YOLO

    video, cikti = Path(video), Path(cikti)
    (cikti / 'kanit').mkdir(parents=True, exist_ok=True)
    log(f'İşleniyor: {video.name}')

    K, fps = c.video_oku(video)
    if not K:
        raise ValueError(f'{video} okunamadı')
    hiz, Hs = c.hizala(K)
    maskeler = c.kisi_maskeleri(K, Hs, seg)
    pose = YOLO(pose_model)   # her videoda takip numaraları sıfırdan başlasın
    kisiler_kare = [c.kisileri_cikar(pose.track(f, persist=True, tracker='bytetrack.yaml', verbose=False)[0])
                    for f in K]
    olaylar, once, sonra = olaylari_cikar(hiz, Hs, maskeler, kisiler_kare, fps)

    for j, o in enumerate(olaylar, start=1):
        t_kanit = min(len(hiz) - 1, int(np.mean(o['temas']) * fps)) if o['temas'] else len(hiz) // 2
        kim = f"kisi {o['kisi']}" if o['kisi'] is not None else 'kisi belirsiz'
        zaman = f"{o['alinma_sn']:.2f} sn" if o['alinma_sn'] is not None else '-'
        img = kanit_gorseli(once, sonra, hiz[t_kanit], o['kutu'], f"{video.name} | bolge {j} | {o['olay']} | {kim} | {zaman}")
        yol = cikti / 'kanit' / f'{video.stem}_bolge{j}.jpg'
        cv2.imwrite(str(yol), img)
        o['kanit'] = yol.name
        o['kanit_sha256'] = c.sha256(yol)

    if video_kaydet:
        _videoya_yaz([ciz(f, H, olaylar, kisiler_kare[t], t / fps) for t, (f, H) in enumerate(zip(K, Hs))],
                     cikti / f'{video.stem}_sonuc.mp4', fps)

    video_hash = c.sha256(video)
    if not olaylar:
        return [dict(video=video.name, bolge=None, olay='DEGISIM YOK', kisi=None, alinma_sn=None, temas=None,
                     gerekce='videonun başı ve sonu arasında kalıcı değişim yok', durum='-',
                     kanit=None, kanit_sha256=None, video_sha256=video_hash)]
    return [dict(video=video.name, bolge=j, olay=o['olay'], kisi=o['kisi'],
                 alinma_sn=None if o['alinma_sn'] is None else round(o['alinma_sn'], 2),
                 temas=None if o['temas'] is None else f"{o['temas'][0]:.2f}–{o['temas'][1]:.2f} sn",
                 gerekce=o['gerekce'],
                 durum='kasa/çıkış takibine devredildi' if o['olay'] == 'URUN ALINDI' else 'insan incelemesi',
                 kanit=o['kanit'], kanit_sha256=o['kanit_sha256'], video_sha256=video_hash)
            for j, o in enumerate(olaylar, start=1)]
