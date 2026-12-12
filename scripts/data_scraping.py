r"""
data_scraping.py: download and compile every input the notebook reads.

Run once from the repository root, before notebooks/false_start_prediction.ipynb:

    python scripts/data_scraping.py               # raw files are already in data/raw/
    python scripts/data_scraping.py --download    # download the raw data first (several hours)

Raw data go to data/raw/ and the compiled inputs to data/prepared/:

    data/prepared/project_tables.xlsx
        sheet kerala_onset       official monsoon onset date over Kerala, 1975-2022, read from
                                 two published tables (Pai & Nair 2009 Table 1, "new criteria";
                                 IMD Pune forecasting-system document, Table-2)
        sheet large_scale_daily  one row per day: Delta-TT, Webster-Yang winds and shear,
                                 MJO RMM1/RMM2/amplitude, Nino 3.4 and IOD of the last completed month
    data/prepared/imd_rain_1deg_daily_1975_2022.nc
        IMD 0.25 deg daily rain averaged to 1 deg cells (rain) and the 30-day rain total
        ending on each day (rain_30d)
    data/prepared/fields_daily_2p5deg_1975_2022.nc
        daily 2.5 deg fields: u850, u200, q850, q700 (NCEP/NCAR Reanalysis 1) and OLR (NOAA)

Data sources
    IMD 0.25 deg gridded daily rainfall (Pai et al. 2014), through the imdlib package
    NCEP/NCAR Reanalysis 1 daily means, NOAA PSL THREDDS/OPeNDAP
    NOAA Interpolated OLR, daily, NOAA PSL
    MJO RMM index, Australian Bureau of Meteorology
    Nino 3.4 and Dipole Mode Index (IOD), NOAA PSL
    Kerala onset dates: Pai & Nair (2009), J. Earth Syst. Sci. 118:123-135, and IMD Pune

One file has to be saved by hand: Pai & Nair (2009) as data/raw/literature/PaiNair.pdf
(free PDF: https://www.ias.ac.in/article/fulltext/jess/118/02/0123-0135).

Needs: numpy pandas xarray netCDF4 openpyxl requests pypdf (and imdlib for --download).
"""
import argparse
import io
import os
import re
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

DATA_DIR = Path('data/raw')              # raw data, as downloaded
PREP_DIR = Path('data/prepared')         # what the notebook reads
START_YEAR, END_YEAR = 1975, 2022
YEARS = list(range(START_YEAR, END_YEAR + 1))

# IMD 0.25 deg rainfall grid (little-endian float32, days x 129 lat x 135 lon, missing = -999)
IMD_LAT0, IMD_LON0, IMD_RES = 6.5, 66.5, 0.25
IMD_NLAT, IMD_NLON = 129, 135
MIN_VALID_FRAC = 0.5                     # minimum land fraction of a 1 degree cell

# Box for the reanalysis predictors: 20S-40N, 30E-120E
LAT_NORTH, LAT_SOUTH = 40, -20
LON_WEST, LON_EAST = 30, 120
HEADERS = {'User-Agent': 'Mozilla/5.0 (CLIMATE420 student project)'}


# =============================================================================
# 1. Download the raw data (optional, --download)
# =============================================================================
def download_url(url, out_path, timeout=600):
    """Save a URL to disk, with 3 tries. Skips the file if it already exists."""
    import requests
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return
    for attempt in range(1, 4):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(out_path + '.part', 'wb') as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            os.replace(out_path + '.part', out_path)
            print('OK  ', url)
            return
        except Exception as e:
            print(f'RETRY {attempt}/3 {url}: {e}')
            time.sleep(10 * attempt)
    print('FAIL', url)


def download_all(first_year=1975, last_year=2024):
    """Download every raw file into DATA_DIR. Files that already exist are skipped,
    so this can be re-run to retry anything that failed. (Only 1975-2022 is used.)"""
    # Climate indices (MJO, Nino 3.4, IOD)
    os.makedirs(DATA_DIR / 'indices', exist_ok=True)
    files = {'rmm.74toRealtime.txt': 'http://www.bom.gov.au/climate/mjo/graphics/rmm.74toRealtime.txt',
             'nino34.long.anom.data': 'https://psl.noaa.gov/data/timeseries/month/data/nino34.long.anom.data',
             'dmi.had.long.data': 'https://psl.noaa.gov/data/timeseries/month/data/dmi.had.long.data'}
    for name, url in files.items():
        download_url(url, str(DATA_DIR / 'indices' / name), timeout=120)

    # Daily OLR
    os.makedirs(DATA_DIR / 'olr', exist_ok=True)
    download_url('https://downloads.psl.noaa.gov/Datasets/interp_OLR/olr.day.mean.nc',
                 str(DATA_DIR / 'olr' / 'olr.day.mean.nc'), timeout=1800)

    # NCEP R1 daily means, cut to the box (OPeNDAP)
    os.makedirs(DATA_DIR / 'ncep_r1_daily', exist_ok=True)
    base = 'https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis.dailyavgs/pressure'
    variables = {'air': [600, 500, 400, 300, 250, 200],   # for Delta-TT (600-200 hPa mean)
                 'uwnd': [850, 200],                     # low-level jet / upper-level wind
                 'shum': [850, 700]}                     # moisture
    for var, levels in variables.items():
        for yr in range(first_year, last_year + 1):
            out_path = DATA_DIR / 'ncep_r1_daily' / f'{var}.{yr}.subset.nc'
            if out_path.exists():
                continue
            ds = xr.open_dataset(f'{base}/{var}.{yr}.nc')
            # NCEP latitude runs north -> south, so slice from north to south
            sub = ds[var].sel(level=levels, lat=slice(LAT_NORTH, LAT_SOUTH),
                              lon=slice(LON_WEST, LON_EAST)).load()
            sub.to_netcdf(out_path)
            ds.close()
            print('OK   NCEP', var, yr)

    # IMD rainfall, one file per year (imdlib)
    import imdlib as imd
    for yr in range(first_year, last_year + 1):
        if not (DATA_DIR / 'imd_rain' / 'rain' / f'{yr}.grd').exists():
            imd.get_data('rain', yr, yr, fn_format='yearwise', file_dir=str(DATA_DIR / 'imd_rain'))
            print('OK   IMD rain', yr)


# =============================================================================
# 2. Kerala onset dates, read from two published tables (no dates typed by hand)
# =============================================================================
IMD_TABLE_URL = 'https://www.imdpune.gov.in/cmpg/lrf/Present_Forecasting_System.pdf'

MONTHS = {'may': 5, 'june': 6, 'jun': 6}
_DATE = r'(\d{1,2})\s*(?:st|nd|rd|th)?\s+(May|June|Jun)\b'
# A table row: a year, then one date, then optionally a second date
ROW_RE = re.compile(r'\b((?:19|20)\d\d)\s+' + _DATE + r'(?:\s+' + _DATE + r')?', re.IGNORECASE)


def parse_rows(text, years, which):
    """Return {year: date} from table rows 'YEAR date [date]'. which = 'first' or 'second' date of the row."""
    text = re.sub(r'\s+', ' ', text)
    out = {}
    for m in ROW_RE.finditer(text):
        yr = int(m.group(1))
        if yr not in years or yr in out:
            continue
        if which == 'second' and m.group(4):
            day, mon = m.group(4), m.group(5)
        else:
            day, mon = m.group(2), m.group(3)
        out[yr] = date(yr, MONTHS[mon.lower()], int(day))
    return out


def pdf_text(data):
    """All the text of a PDF (given as bytes)."""
    from pypdf import PdfReader
    return ' '.join(p.extract_text() or '' for p in PdfReader(io.BytesIO(data)).pages)


def fetch(url, save_as):
    """The file's bytes: from save_as if it is already there, else download it."""
    import requests
    if save_as.exists() and save_as.stat().st_size > 0:
        return save_as.read_bytes()
    r = requests.get(url, headers=HEADERS, timeout=120)
    r.raise_for_status()
    save_as.parent.mkdir(parents=True, exist_ok=True)
    save_as.write_bytes(r.content)
    return r.content


def kerala_onset_table():
    """1975-2007 from Pai & Nair (2009) Table 1 ("new criteria" column), 2005-2022 from the
    IMD Pune Table-2 (actual onset date). Stops if the sources disagree in the overlap
    (2005-2007) or if a year is missing."""
    # Pai & Nair (2009), Table 1 only (from its caption to the sentence after it)
    text = re.sub(r'\s+', ' ', pdf_text((DATA_DIR / 'literature' / 'PaiNair.pdf').read_bytes()))
    start = text.find('Table 1.')
    end = text.find('For this study', start)
    pai_nair = parse_rows(text[start:end], range(1971, 2008), which='second')

    # IMD Pune, Table-2 (columns: Year | Actual | Forecast -> first date)
    text = re.sub(r'\s+', ' ', pdf_text(fetch(IMD_TABLE_URL, DATA_DIR / 'onset_sources' / 'imd_present_forecasting_system.pdf')))
    start = text.find('Performance of operational forecast for the date of monsoon onset')
    imd_table = parse_rows(text[start:], range(2005, END_YEAR + 1), which='first')

    # Merge the two sources and check that they agree where they overlap
    merged = {}
    for name, d in [('Pai & Nair 2009 Table 1 (new criteria)', pai_nair),
                    ('IMD Pune forecasting-system doc, Table-2', imd_table)]:
        print(f'{name}: {len(d)} years')
        for yr, dt in d.items():
            assert yr not in merged or merged[yr][0] == dt, f'Sources disagree for {yr}'
            merged.setdefault(yr, (dt, name))
    missing = [y for y in YEARS if y not in merged]
    assert not missing, f'Missing years: {missing}'

    return pd.DataFrame([{'year': yr, 'onset_date': merged[yr][0].isoformat(),
                          'onset_doy': merged[yr][0].timetuple().tm_yday,
                          'days_from_june1': (merged[yr][0] - date(yr, 6, 1)).days,
                          'source': merged[yr][1]} for yr in YEARS])


# =============================================================================
# 3. IMD rain averaged to 1 degree cells
# =============================================================================
def read_imd_year(data_dir, year):
    """Return (dates, rain[days, lat, lon]) for one year, NaN where missing."""
    path = Path(data_dir) / 'imd_rain' / 'rain' / f'{year}.grd'
    raw = np.fromfile(path, dtype='<f4')
    days = raw.size // (IMD_NLAT * IMD_NLON)
    dates = pd.date_range(f'{year}-01-01', periods=days, freq='D')
    assert dates[-1] == pd.Timestamp(f'{year}-12-31'), f'{path} is not a full year'
    rain = raw.reshape(days, IMD_NLAT, IMD_NLON).astype(np.float64)
    rain[rain < 0] = np.nan  # -999 = outside India / missing
    return dates, rain


def coarsen_to_1deg(rain, min_valid_frac):
    """Average 0.25 deg rain to 1 deg cells whose edges are whole degrees.
    Cells with fewer than min_valid_frac of their 16 sub-points on land are NaN."""
    lat0_cell, lon0_cell = np.floor(IMD_LAT0), np.floor(IMD_LON0)
    pad_lat0 = int(round((IMD_LAT0 - lat0_cell) / IMD_RES))  # 2 points
    pad_lon0 = int(round((IMD_LON0 - lon0_cell) / IMD_RES))
    n = int(round(1 / IMD_RES))  # 4 sub-points per degree
    nlat_p = int(np.ceil((IMD_NLAT + pad_lat0) / n)) * n
    nlon_p = int(np.ceil((IMD_NLON + pad_lon0) / n)) * n
    days = rain.shape[0]
    padded = np.full((days, nlat_p, nlon_p), np.nan)
    padded[:, pad_lat0:pad_lat0 + IMD_NLAT, pad_lon0:pad_lon0 + IMD_NLON] = rain
    blocks = padded.reshape(days, nlat_p // n, n, nlon_p // n, n)
    valid = np.isfinite(blocks)
    count = valid.sum(axis=(2, 4))
    total = np.where(valid, blocks, 0.0).sum(axis=(2, 4))
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = total / count
    mean[count < min_valid_frac * n * n] = np.nan
    cell_lats = lat0_cell + 0.5 + np.arange(nlat_p // n)
    cell_lons = lon0_cell + 0.5 + np.arange(nlon_p // n)
    return mean, cell_lats, cell_lons


def build_rain_1deg():
    """1 deg daily rain and its 30-day total. The year before the start is read too (if present)
    so that rain_30d is defined from Jan 1 of the first year."""
    first = DATA_DIR / 'imd_rain' / 'rain' / f'{START_YEAR - 1}.grd'
    load_years = ([START_YEAR - 1] if first.exists() else []) + YEARS
    parts = []
    for yr in load_years:
        d, r = read_imd_year(DATA_DIR, yr)
        r1, lats, lons = coarsen_to_1deg(r, MIN_VALID_FRAC)
        # float64 rain: used for the labels
        parts.append(xr.DataArray(r1, dims=('time', 'lat', 'lon'), coords={'time': d, 'lat': lats, 'lon': lons}))
        print('  IMD rain', yr)
    rain = xr.concat(parts, dim='time')
    # rain_30d is built from float32 rain: 30 days ending on (and including) each day
    rain_30d = rain.astype('float32').rolling(time=30, min_periods=30).sum()
    keep_t = slice(f'{START_YEAR}-01-01', f'{END_YEAR}-12-31')
    return xr.Dataset({'rain': rain.sel(time=keep_t), 'rain_30d': rain_30d.sel(time=keep_t).astype('float32')})


# =============================================================================
# 4. Large-scale indices and gridded fields
# =============================================================================
# Delta-TT boxes (Mitsui & Boers): north box minus south box
TT_NORTH = dict(lat=(5, 35), lon=(30, 110))
TT_SOUTH = dict(lat=(-15, 5), lon=(30, 110))
# Webster-Yang monsoon index box for the large-scale wind columns
WY_BOX = dict(lat=(0, 20), lon=(40, 110))
# Reanalysis box (same as the download)
BOX = dict(lat=(-20, 40), lon=(30, 120))


def box_mask(da, lat, lon):
    """Select a lat/lon box whether latitude runs north->south or not."""
    return da.sel(lat=da.lat[(da.lat >= lat[0]) & (da.lat <= lat[1])],
                  lon=da.lon[(da.lon >= lon[0]) & (da.lon <= lon[1])])


def area_mean(da, lat, lon):
    """Area-weighted (cos latitude) mean over a lat/lon box."""
    sub = box_mask(da, lat, lon)
    w = np.cos(np.deg2rad(sub.lat))
    return sub.weighted(w).mean(('lat', 'lon'))


def pressure_mean(da):
    """Pressure-weighted vertical mean (trapezoid rule). The levels are unevenly spaced,
    so a plain average would over-weight the upper levels."""
    da = da.sortby('level')
    p = da.level.values.astype(float)
    trapezoid = getattr(np, 'trapezoid', None) or np.trapz   # name differs by numpy version
    integral = trapezoid(da.values, x=p, axis=da.get_axis_num('level'))
    dims = [d for d in da.dims if d != 'level']
    return xr.DataArray(integral / (p.max() - p.min()), dims=dims, coords={d: da[d] for d in dims})


def ncep_path(var, yr):
    return DATA_DIR / 'ncep_r1_daily' / f'{var}.{yr}.subset.nc'


def build_dtt(years):
    """Delta-TT: 600-200 hPa mean temperature, north box minus south box, one value per day."""
    parts = []
    for yr in years:
        with xr.open_dataset(ncep_path('air', yr)) as ds:
            t = pressure_mean(ds['air'].sel(level=[600, 500, 400, 300, 250, 200]).load())
        parts.append(pd.DataFrame({'tt_north': area_mean(t, **TT_NORTH).values,
                                   'tt_south': area_mean(t, **TT_SOUTH).values},
                                  index=pd.DatetimeIndex(t.time.values).normalize()))
    df = pd.concat(parts)
    df['dtt'] = df['tt_north'] - df['tt_south']
    return df


def load_ncep_field(var, levels, years):
    """One NCEP variable, all years joined along time."""
    parts = []
    for yr in years:
        with xr.open_dataset(ncep_path(var, yr)) as ds:
            parts.append(ds[var].sel(level=levels).load())
    da = xr.concat(parts, dim='time')
    da['time'] = pd.DatetimeIndex(da.time.values).normalize()
    return da


def load_olr(dates):
    with xr.open_dataset(DATA_DIR / 'olr' / 'olr.day.mean.nc') as ds:
        olr = box_mask(ds['olr'], **BOX)
        olr = olr.sel(time=slice(str(dates[0].date()), str(dates[-1].date()))).load()
    olr['time'] = pd.DatetimeIndex(olr.time.values).normalize()
    return olr


def load_rmm():
    """Bureau of Meteorology RMM file: year month day RMM1 RMM2 phase amplitude. Missing = 1.E36 or 999."""
    rows = []
    with open(DATA_DIR / 'indices' / 'rmm.74toRealtime.txt', encoding='utf-8', errors='replace') as f:
        for line in f:
            tok = line.split()
            if len(tok) < 7 or not tok[0].isdigit():
                continue
            rows.append([int(tok[0]), int(tok[1]), int(tok[2])] + [float(x) for x in tok[3:7]])
    df = pd.DataFrame(rows, columns=['year', 'month', 'day', 'rmm1', 'rmm2', 'rmm_phase', 'rmm_amp'])
    df.index = pd.to_datetime(df[['year', 'month', 'day']])
    df = df[['rmm1', 'rmm2', 'rmm_amp']]    # phase dropped: it is a position on a circle
    df = df.mask(df.abs() >= 999)
    df.loc[df.isna().any(axis=1)] = np.nan
    return df[~df.index.duplicated()]


def load_psl_monthly(path, name):
    """NOAA PSL monthly format: rows of year + 12 values; values at or below -99 are missing."""
    vals = {}
    with open(path, encoding='utf-8', errors='replace') as f:
        lines = f.read().splitlines()
    y0, y1 = int(lines[0].split()[0]), int(lines[0].split()[1])
    for line in lines[1:]:
        tok = line.split()
        if len(tok) != 13:
            continue
        try:
            yr, row = int(tok[0]), [float(x) for x in tok[1:]]
        except ValueError:
            continue
        if y0 <= yr <= y1:
            for m, v in enumerate(row, start=1):
                vals[pd.Timestamp(yr, m, 1)] = np.nan if v <= -99 else v
    return pd.Series(vals, name=name).sort_index()


def monthly_to_daily_prev_month(monthly, dates):
    """Each day gets the value of the previous calendar month (the last complete month)."""
    prev_month_start = (dates.to_period('M') - 1).to_timestamp()
    return pd.Series(monthly.reindex(prev_month_start).values, index=dates)


def build_large_scale():
    """The daily large-scale table and the daily 2.5 deg fields."""
    dates = pd.date_range(f'{START_YEAR}-01-01', f'{END_YEAR}-12-31', freq='D')
    dtt = build_dtt(YEARS)
    u = load_ncep_field('uwnd', [850, 200], YEARS)
    q = load_ncep_field('shum', [850, 700], YEARS)
    olr = load_olr(dates)
    rmm = load_rmm()
    nino = load_psl_monthly(DATA_DIR / 'indices' / 'nino34.long.anom.data', 'nino34')
    dmi = load_psl_monthly(DATA_DIR / 'indices' / 'dmi.had.long.data', 'dmi')

    # One row per day, the same for every cell
    table = pd.DataFrame(index=dates)
    table.index.name = 'date'
    table['year'], table['month'], table['day'], table['doy'] = dates.year, dates.month, dates.day, dates.day_of_year
    table = table.join(dtt[['dtt', 'tt_north', 'tt_south']])
    table['u850_wy'] = area_mean(u.sel(level=850), **WY_BOX).to_series().reindex(dates)
    table['u200_wy'] = area_mean(u.sel(level=200), **WY_BOX).to_series().reindex(dates)
    table['wy_shear'] = table['u850_wy'] - table['u200_wy']
    table = table.join(rmm.reindex(dates))
    table['nino34_prev_month'] = monthly_to_daily_prev_month(nino, dates)
    table['dmi_prev_month'] = monthly_to_daily_prev_month(dmi, dates)

    # Gridded fields on the 2.5 deg NCEP grid (OLR is on the same grid)
    fields = xr.Dataset({'u850': u.sel(level=850, drop=True), 'u200': u.sel(level=200, drop=True),
                         'q850': q.sel(level=850, drop=True), 'q700': q.sel(level=700, drop=True)}).reindex(time=dates)
    fields['olr'] = olr.reindex(time=dates).reindex(lat=fields.lat, lon=fields.lon, method='nearest', tolerance=0.01)
    fields = fields.astype('float32')
    return table, fields


# =============================================================================
# 5. Run everything and write data/prepared/
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--download', action='store_true', help='download the raw data into data/raw/ first')
    args = parser.parse_args()

    PREP_DIR.mkdir(parents=True, exist_ok=True)
    if args.download:
        download_all()

    kerala = kerala_onset_table()

    table, fields = build_large_scale()
    fields.to_netcdf(PREP_DIR / 'fields_daily_2p5deg_1975_2022.nc',
                     encoding={v: {'zlib': True, 'complevel': 4} for v in fields.data_vars})

    rain_ds = build_rain_1deg()
    rain_ds.to_netcdf(PREP_DIR / 'imd_rain_1deg_daily_1975_2022.nc',
                      encoding={v: {'zlib': True, 'complevel': 4} for v in rain_ds.data_vars})

    # The large-scale table is rounded to 4 decimals (written as text with '%.4f' and read back)
    # before it goes into Excel
    table_4dp = pd.read_csv(io.StringIO(table.to_csv(float_format='%.4f')), parse_dates=['date'], index_col='date')
    with pd.ExcelWriter(PREP_DIR / 'project_tables.xlsx') as xl:
        kerala.to_excel(xl, sheet_name='kerala_onset', index=False)
        table_4dp.to_excel(xl, sheet_name='large_scale_daily')
    print('Wrote', PREP_DIR / 'project_tables.xlsx')


if __name__ == '__main__':
    main()
