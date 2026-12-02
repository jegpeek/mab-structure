"""The inputs of mabfft's PSF model: per-epoch STPSF PSFs for the F444W mosaics, and each epoch's detector
orientation on the mosaic grid.

The PSFs are not in the repository; `make` writes them to mabfft.config.PSF_DIR (data/products/psf_stpsf/ under
$MABSF_DATA), where mabfft reads them when it fits (the cached fits in results/fft do not need them). It needs:
  * pip install -e .[psf]  (stpsf and pysiaf; the cached fits were made with stpsf 2.3.1);
  * STPSF's data files (see the stpsf installation instructions);
  * network access: each epoch's wavefront (OPD) map is fetched from MAST.
The geometry is shipped with the repository (results/fft/geometry.json); `geom` rewrites it from the mosaic headers.

make   : STPSF 2.x NIRCam PSF for each epoch: detector NRCB5 (the data are module B; the package's file is NRCA5),
         F444W, detector center, the WSS OPD closest in time to the epoch (MAST), default detector effects
         (charge diffusion 18 mas, IPC) and jitter (0.8 mas). Extension OVERDIST (4x oversampled, science frame).
         Also epoch 1 at a detector corner (CORNER) to gauge field dependence.
         -> mabfft.config.PSF_DIR: epoch<k>.fits, epoch1_corner.fits, log.json
geom   : the local science-frame -> mosaic-pixel Jacobian M (d mosaic px / d sci px) for each epoch, from pysiaf
         (NRCB5_FULL) with the attitude in the mosaic headers ((V2, V3) = (0, 0), RA_V1, DEC_V1, PA_V3).
         -> mabfft.config.GEOMETRY_FILE (results/fft/geometry.json)

    python scripts/psf_stpsf.py make | geom  [--psf-dir DIR] [--out DIR]
"""
import argparse
import glob
import json
import os

import numpy as np
import pysiaf
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from pysiaf.utils import rotations

import mabfft.config
import mabsf.config
import mabsf.data

PSFDIR = mabfft.config.PSF_DIR
OUT = os.path.dirname(mabfft.config.GEOMETRY_FILE)
MOS = mabsf.data.inputs('mosaics')
APERTURE = 'NRCB5_FULL'
CORNER = (200, 200)                               # detector position of the field-dependence PSF [sci px]
OVERSAMPLE = 4                                    # STPSF oversampling of the OVERDIST extension
FOV_PIXELS = 159                                  # STPSF field of view [detector px]


# ----------------------------------------------------------------------------------------------- PSFs
def epochs():
    """[(epoch number 1..7, observation id, MJD)] from the package's config."""
    return [(i + 1, obs, mjd) for i, (obs, mjd) in enumerate(mabsf.config.EPOCHS)]


def make_one(mjd, position):
    """The STPSF NIRCam F444W PSF on NRCB5 at one detector position, with the WSS OPD closest in time.

    mjd : the epoch's MJD;  position : (x, y) detector position [sci px]
    """
    import stpsf                                  # imported here: only make needs it, and its import is slow
    nircam = stpsf.NIRCam()
    nircam.filter = 'F444W'
    nircam.detector = APERTURE.split('_')[0]
    nircam.detector_position = position
    nircam.load_wss_opd_by_date(Time(mjd, format='mjd').isot, choice='closest', verbose=False, plot=False)
    return nircam.calc_psf(fov_pixels=FOV_PIXELS, oversample=OVERSAMPLE), nircam.detector


def make(psf_dir=PSFDIR):
    """Write each epoch's PSF at the detector center, epoch 1's also at CORNER, and a log.

    psf_dir : output directory
    """
    os.makedirs(psf_dir, exist_ok=True)
    center = (aperture().XSciSize // 2, aperture().YSciSize // 2)
    log = {}
    for k, obs, mjd in epochs():
        for tag, position in (('', center), ('_corner', CORNER)):
            if tag and k != 1:
                continue
            psf, detector = make_one(mjd, position)
            psf[0].header['EPOCH'] = k
            psf[0].header['OBSID'] = obs
            psf[0].header['EPMJD'] = mjd
            name = 'epoch%d%s' % (k, tag)
            psf.writeto(os.path.join(psf_dir, name + '.fits'), overwrite=True)
            header = psf['OVERDIST'].header
            log[name] = dict(obs=obs, mjd=mjd, det=detector, pos=position, opd=header['OPD_FILE'],
                             chdf=header.get('CHDFSIGM'), ipc=header.get('IPCINST'))
            print(k, tag, log[name], flush=True)
    with open(os.path.join(psf_dir, 'log.json'), 'w') as f:
        json.dump(log, f, indent=1)


# ----------------------------------------------------------------------------------------------- geometry
def aperture():
    """The pysiaf NRCB5_FULL aperture."""
    return pysiaf.Siaf('NIRCam')[APERTURE]


def jac_sci_to_mosaic(att, wcs, h=5.0):
    """The Jacobian d(mosaic x, y) / d(sci x, y) at the detector's reference pixel, by finite differences, and that
    pixel's mosaic position.

    att : pysiaf attitude matrix;  wcs : the mosaic WCS;  h : finite-difference step [sci px]
    """
    ap = aperture()
    ap.set_attitude_matrix(att)
    x, y = ap.XSciRef, ap.YSciRef
    pts = np.array([[x, y], [x + h, y], [x, y + h]])
    ra, dec = ap.sci_to_sky(pts[:, 0], pts[:, 1])
    px, py = wcs.world_to_pixel_values(ra, dec)
    return np.array([[px[1] - px[0], px[2] - px[0]], [py[1] - py[0], py[2] - py[0]]]) / h, (px[0], py[0])


def science_wcs():
    """The WCS of the north-up science mosaics (epoch 1's file; all share the grid)."""
    path = glob.glob(os.path.join(MOS, 'mosaic_05451001001_*.fits'))[0]
    with fits.open(path) as h:
        header = h['NO_STARS'].header if 'NO_STARS' in [hdu.name for hdu in h] else h[1].header
    return WCS(header)


def geom(out_dir=OUT):
    """Write each epoch's science-mosaic Jacobian M (the M_science entries mabfft.model.load_psfs reads).

    out_dir : output directory (geometry.json)
    """
    os.makedirs(out_dir, exist_ok=True)
    wsci = science_wcs()
    res = {}
    for k, obs, mjd in epochs():
        path = glob.glob(os.path.join(MOS, 'mosaic_%s_*.fits' % obs))[0]
        h = fits.getheader(path, 0)
        att = rotations.attitude(0.0, 0.0, h['RA_V1'], h['DEC_V1'], h['PA_V3'])
        M = jac_sci_to_mosaic(att, wsci)[0]
        res[k] = dict(M_science=M.tolist(), PA_APER=h['PA_APER'], PA_V3=h['PA_V3'], roll_pkg=mabsf.config.ROLLS_DEG[k - 1])
        print('epoch %d: det(M) %+.4f (scale %.4f), angle of sci +x in mosaic %.2f deg, PA_APER %.2f, pkg roll %.1f'
              % (k, np.linalg.det(M), np.sqrt(abs(np.linalg.det(M))), np.degrees(np.arctan2(M[1, 0], M[0, 0])),
                 h['PA_APER'], mabsf.config.ROLLS_DEG[k - 1]))
    with open(os.path.join(out_dir, 'geometry.json'), 'w') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('what', choices=('make', 'geom'))
    parser.add_argument('--psf-dir', default=PSFDIR)
    parser.add_argument('--out', default=OUT)
    args = parser.parse_args()
    if args.what == 'make':
        make(args.psf_dir)
    else:
        geom(args.out)
