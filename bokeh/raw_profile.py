"""DNG camera colour. Standalone JTL and the Bokeh Lab reader use identical math."""
from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np
import tifffile


SRGB_XYZ=np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]])

def determinant3(matrix):
    # 3x3 determinant/inverse without LAPACK: np.linalg.det/inv reach OpenBLAS's
    # parallel dgetrf, whose stack probe exceeds the 512 KB stack of a Qt pool
    # thread and faults (SIGBUS) while a RAW is being opened.
    (a,b,c),(d,e,f),(g,h,i)=matrix
    return a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)

def inverse3(matrix):
    (a,b,c),(d,e,f),(g,h,i)=matrix
    det=a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)
    if not np.isfinite(det) or abs(det)<1e-12:raise ValueError('矩阵不可逆。')
    return np.array([[e*i-f*h,c*h-b*i,b*f-c*e],[f*g-d*i,a*i-c*g,c*d-a*f],[d*h-e*g,b*g-a*h,a*e-b*d]],'d')/det


def linear_basis(xyz):
    # This is a fixed change of coordinates, with ONE radiometric scale.
    # Retain scene chromaticity. Never adapt a scene white in the decoder.
    cam = np.asarray(xyz, 'd') @ SRGB_XYZ
    scale = cam[1].sum()
    if not np.isfinite(cam).all() or scale <= 0 or abs(determinant3(cam)) < 1e-8:
        raise ValueError('无效的 RAW 色彩矩阵。')
    return (inverse3(cam)*scale).astype('f')


BRADFORD = np.array([[.8951, .2664, -.1614], [-.7502, 1.7135, .0367], [.0389, -.0685, 1.0296]])
D50 = np.array([.3457 / .3585, 1., (1 - .3457 - .3585) / .3585])
D65 = SRGB_XYZ.sum(axis=1)
XYZ_SRGB = inverse3(SRGB_XYZ)
ILLUMINANTS = {1: 5500, 2: 4200, 3: 2856, 4: 5500, 9: 5500, 10: 6500, 11: 7500,
               12: 6400, 13: 5000, 14: 4150, 15: 3450, 17: 2856, 18: 4874,
               19: 6774, 20: 5503, 21: 6504, 22: 7504, 23: 5003, 24: 3200}
# Robertson isotherms (Wyszecki and Stiles, Color Science, 2nd ed., p. 228).
ISOTHERMS = np.array([
    (0,.18006,.26352,-.24341), (10,.18066,.26589,-.25479), (20,.18133,.26846,-.26876),
    (30,.18208,.27119,-.28539), (40,.18293,.27407,-.30470), (50,.18388,.27709,-.32675),
    (60,.18494,.28021,-.35156), (70,.18611,.28342,-.37915), (80,.18740,.28668,-.40955),
    (90,.18880,.28997,-.44278), (100,.19032,.29326,-.47888), (125,.19462,.30141,-.58204),
    (150,.19962,.30921,-.70471), (175,.20525,.31647,-.84901), (200,.21142,.32312,-1.0182),
    (225,.21807,.32909,-1.2168), (250,.22511,.33439,-1.4512), (275,.23247,.33904,-1.7298),
    (300,.24010,.34308,-2.0637), (325,.24702,.34655,-2.4681), (350,.25591,.34951,-2.9641),
    (375,.26400,.35200,-3.5814), (400,.27218,.35407,-4.3633), (425,.28039,.35577,-5.3762),
    (450,.28863,.35714,-6.7262), (475,.29685,.35823,-8.5955), (500,.30505,.35907,-11.324),
    (525,.31320,.35968,-15.628), (550,.32129,.36011,-23.325),
    (575,.32931,.36038,-40.770), (600,.33724,.36051,-116.45),
])


def values(tags, code, default=None):
    tag = tags.get(code)
    if tag is None:
        return None if default is None else np.atleast_1d(default)
    items = np.asarray(tag.value, dtype=np.float64).ravel()
    if int(tag.dtype) in (5, 10):
        if np.any(items[1::2] == 0):
            raise ValueError(f'Linear DNG: invalid rational value in tag {code}')
        items = items[::2] / items[1::2]
    if not np.isfinite(items).all():
        raise ValueError(f'Linear DNG: invalid value in tag {code}')
    return items


def adapt(source, destination):
    cone = BRADFORD @ source
    if np.any(cone <= 0):
        raise ValueError('Linear DNG: invalid white point')
    return inverse3(BRADFORD) @ (((BRADFORD @ destination) / cone)[:, None] * BRADFORD)


def temperature(xyz):
    denominator = xyz @ [1., 15., 3.]
    u, v = (xyz[:2] * [4., 6.]) / denominator
    mired, tu, tv, slope = ISOTHERMS.T
    distances = ((v - tv) - slope * (u - tu)) / np.hypot(1, slope)
    for index in range(1, len(distances)):
        if distances[index] <= 0 or index == len(distances) - 1:
            first, second = distances[index - 1:index + 1]
            weight = np.clip(first / (first - second), 0, 1) if first != second else 0
            return (1 - weight) * mired[index - 1] + weight * mired[index]


# ColorMatrix, CameraCalibration, ForwardMatrix, CalibrationIlluminant.
SLOTS = ((50721, 50723, 50964, 50778), (50722, 50724, 50965, 50779),
         (52531, 52530, 52532, 52529))


def fixed_matrix(tags, *, baseline=True):
    """Use only a fixed input basis. No as-shot interpolation or adaptation."""
    individual = np.diag(np.broadcast_to(values(tags,50727,[1,1,1]),(3,)))
    matches = getattr(tags.get(50931),'value','') == getattr(tags.get(50932),'value','')
    profiles=[]
    for color,calibration,forward,illuminant in SLOTS:
        cm=values(tags,color)
        if cm is None:
            continue
        cc=values(tags,calibration,np.eye(3)).reshape(3,3) if matches else np.eye(3)
        k=ILLUMINANTS.get(int(values(tags,illuminant,0)[0]))
        profiles.append((abs(6504-k) if k else 10000,individual @ cc @ cm.reshape(3,3)))
    if not profiles:
        raise ValueError('Linear DNG: missing camera color matrix')
    fixed=min(profiles,key=lambda pair: pair[0])[1]
    ev=float(values(tags,50730,0)[0]) if baseline else 0.
    if not -127 < ev < 127:
        raise ValueError('Linear DNG: invalid exposure calibration')
    return linear_basis(fixed)*np.float32(2.**ev)


def working_matrix(tags):
    def matrix(code):
        data = values(tags, code)
        return None if data is None else data.reshape(3, 3)

    analog = np.diag(np.broadcast_to(values(tags, 50727, [1, 1, 1]), (3,)))
    calibrate = getattr(tags.get(50931), 'value', '') == getattr(tags.get(50932), 'value', '')
    profiles = []
    for color, calibration, forward, illuminant in SLOTS:
        cm = matrix(color)
        if cm is not None:
            cc = matrix(calibration) if calibrate else None
            profiles.append((cm, np.eye(3) if cc is None else cc, matrix(forward),
                             ILLUMINANTS.get(int(values(tags, illuminant, 0)[0]))))
    if not profiles:
        raise ValueError('Linear DNG: missing camera color matrix')
    cm, cc, fm, t1 = profiles[0]
    neutral = values(tags, 50728)
    xy = values(tags, 50729)
    white = None if xy is None else np.array([xy[0], xy[1], 1 - xy.sum()]) / xy[1]
    if neutral is None and white is None:
        raise ValueError('Linear DNG: missing as-shot white balance')
    try:
        if len(profiles) == 3:
            # Bracket the estimated illuminant with two calibrated profiles.
            known = sorted((p for p in profiles if p[3]), key=lambda p: p[3])
            if len(known) >= 2:
                if len(known) == 3:
                    mid, cal = known[1][:2]
                    point = white if white is not None else inverse3(analog @ cal @ mid) @ neutral
                    known = known[:2] if temperature(point) >= 1e6 / known[1][3] else known[1:]
                profiles = known
                cm, cc, fm, t1 = profiles[0]
        if len(profiles) == 2:
            cm2, cc2, fm2, t2 = profiles[1]
            if t1 and t2 and t1 != t2:
                m1, m2 = 1e6 / t1, 1e6 / t2
                mired = temperature(white) if white is not None else (m1 + m2) / 2
                for _ in range(40):
                    weight = float(np.clip((mired - m2) / (m1 - m2), 0, 1))
                    mixed_cm = weight * cm + (1 - weight) * cm2
                    mixed_cc = weight * cc + (1 - weight) * cc2
                    if neutral is None:
                        break
                    updated = temperature(inverse3(analog @ mixed_cc @ mixed_cm) @ neutral)
                    if abs(updated - mired) < 0.001:
                        break
                    mired = (mired + updated) / 2
                cm, cc = mixed_cm, mixed_cc
                fm = weight * fm + (1 - weight) * fm2 if fm is not None and fm2 is not None else None
        individual = analog @ cc
        camera_xyz = inverse3(individual @ cm)
        if neutral is None:
            neutral = individual @ cm @ white
        if neutral.shape != (3,) or np.any(neutral <= 0):
            raise ValueError('Linear DNG: invalid as-shot white balance')
        # Keep the green-channel scale, as in sensor.read and the N7 preview.
        if fm is None:
            white = camera_xyz @ neutral
            transform = adapt(white / white[1], D65) @ camera_xyz * (neutral[1] / white[1])
        else:
            reference = inverse3(individual)
            fm = fm * (D50 / fm.sum(axis=1))[:, None]
            transform = adapt(D50, D65) @ fm @ ((neutral[1] / (reference @ neutral))[:, None] * reference)
        baseline = float(values(tags, 50730, 0)[0])
        result = (XYZ_SRGB @ transform * 2.0**baseline).astype('f')
        if not np.isfinite(result).all():
            raise ValueError('Linear DNG: invalid color or exposure calibration')
        return result, (neutral[1] / neutral).astype('f')
    except OverflowError as error:
        raise ValueError('Linear DNG: invalid color or exposure calibration') from error


# Small, detached metadata only. A TiffTag can point back to an open preview
# or to a temporary converter file that no longer exists during export.
@dataclass(frozen=True)
class Field:
    dtype: int
    value: object


@dataclass(frozen=True)
class Profile:
    source: str
    tags: dict
    fixed: np.ndarray
    display: np.ndarray | None
    detail: str

    def matrix(self, spectral):
        if not spectral and self.display is None:
            raise ValueError('缺少有效的拍摄白平衡，无法应用拍摄色彩。')
        return self.fixed if spectral else self.display


PROFILE = {50932, 50936, *(k for group in SLOTS for k in (group[0], group[2], group[3]))}
CAMERA = {50727, 50931, *(group[1] for group in SLOTS)}
LIGHT = {50728, 50729}
FIELDS = PROFILE | CAMERA | LIGHT | {50730}
ERRORS = (ValueError, ArithmeticError, TypeError, IndexError, KeyError, struct.error, OSError)


def fields(root, raw):
    result = {}
    for page in (root, raw) if root is not raw else (root,):
        for k in FIELDS:
            t = page.tags.get(k)
            if t is None or not 0 < t.count <= (512 if k in (50931,50932,50936) else 9):
                continue
            try:
                if (k in (50931,50932,50936) and int(t.dtype)==2) or (
                        k not in (50931,50932,50936) and int(t.dtype) in (3,4,5,8,9,10,11,12)):
                    result[k] = Field(int(t.dtype), t.value)
            except ERRORS:
                continue
    return result


def _embedded(stream, base):
    """Read one ExtraCameraProfiles entry. Offsets are relative to the DCP header."""
    stream.seek(base)
    head = stream.read(8)
    if len(head) != 8 or head[:2] not in (b'II', b'MM'):
        return {}
    endian = '<' if head[:2] == b'II' else '>'
    magic, offset = struct.unpack(endian+'HI', head[2:])
    if magic != 0x4352 or offset < 8:
        return {}
    stream.seek(base+offset)
    count, = struct.unpack(endian+'H', stream.read(2))
    if not 0 < count <= 256:
        return {}
    table = stream.read(12*count)
    parsed = {}
    for key, kind, n, value in struct.iter_unpack(endian+'HHI4s', table):
        if key not in PROFILE or kind not in (2,3,4,5,10) or n < 1:
            continue
        if key in (50936,50932):
            if kind != 2 or n > 512:
                continue
        elif n > 9 or kind == 2:
            continue
        fmt = endian + {2:'s',3:'H',4:'I',5:'II',10:'ii'}[kind]*n
        length = struct.calcsize(fmt)
        if length > 4:
            pos, = struct.unpack(endian+'I', value)
            stream.seek(base+pos)
            value = stream.read(length)
        if kind == 2:
            data = value[:length].rstrip(b'\0').decode('utf8',errors='replace')
        else:
            items = struct.unpack(fmt, value[:length])
            data = items[0] if len(items) == 1 else items
        parsed[key] = Field(kind, data)
    # A user-installed DCP or another matching Adobe look isn't a source profile.
    name = getattr(parsed.get(50936), 'value', '')
    return parsed if name.strip().casefold() == 'embedded' else {}


def _alternates(path, root, tags):
    extra = root.tags.get(50933)
    if extra is None or not 0 < extra.count <= 64 or int(extra.dtype) not in (4,13,16,18):
        return
    try:
        offsets = np.atleast_1d(extra.value)
        with Path(path).open('rb') as stream:
            for offset in offsets:
                try:
                    profile = _embedded(stream, int(offset))
                    if profile:
                        # The DCP owns its signature and matrices. Per-camera
                        # calibration, balance and exposure belong to the IFD.
                        yield {k:v for k,v in tags.items() if k not in PROFILE} | profile
                except ERRORS:
                    continue
    except ERRORS:
        return


def _is_adobe(root, tags):
    software = str(root.tags.valueof(305, '')).lower()
    name = str(getattr(tags.get(50936),'value','')).strip().lower()
    return name != 'embedded' and (software.startswith('adobe dng converter') or name.startswith('adobe '))


def _label(tags):
    return 'embedded' if str(getattr(tags.get(50936),'value','')).strip().casefold()=='embedded' else 'raw'


def _original(path):
    # Do not ask a RAW library for its model table. Only attached calibration
    # from the input file itself counts. Skip non-TIFF containers cheaply.
    with path.open('rb') as stream:
        if stream.read(4) not in (b'II*\0',b'MM\0*',b'II+\0',b'MM\0+',b'IIU\0',b'IIRO',b'MMOR'):
            return
    with tifffile.TiffFile(path) as doc:
        root = doc.pages[0]
        pages = [root, *list(root.pages or ())]
        if not any(p.photometric in (32803,34892) for p in pages):
            pages.extend(p for p in doc.pages if p.offset!=root.offset)
        raw = max((p for p in pages if p.photometric in (32803,34892)
                   and not int(p.subfiletype) & 1),
                  key=lambda p:p.imagewidth*p.imagelength,default=root)
        tags = fields(root,raw)
        if not _is_adobe(root,tags):
            yield _label(tags),tags
        for p in _alternates(path,root,tags):
            yield 'embedded',p


def _light(tags):
    for k, size in ((50728,3), (50729,2)):
        if k not in tags:
            continue
        try:
            a = values(tags,k)
            if a.size == size and np.all(a>0) and (size==3 or a.sum()<1):
                return {k:tags[k]}
        except ERRORS:
            pass
    return {}


def _usable_matrix(a):
    if a.size != 9 or not np.isfinite(a).all():
        return False
    m = a.reshape(3,3)
    return abs(determinant3(m)) > 1.e-8 * float(np.max(abs(m)))**3


def _profile(source, tags, adc):
    # Keep the scale of the decoded samples. Only the profile changes.
    selected = {k:v for k,v in tags.items() if k in (50727,50931,50932,50936)}
    if 50730 in adc:
        selected[50730] = adc[50730]
    selected.update(_light(tags) or _light(adc))
    good = []
    for cm, cc, fm, lamp in SLOTS:
        if cm not in tags:
            continue
        try:
            if not _usable_matrix(values(tags,cm)):
                continue
            part = {cm:tags[cm]}
            if cc in tags and getattr(tags.get(50931),'value','') == getattr(tags.get(50932),'value',''):
                part[cc] = tags[cc]
            if lamp in tags:
                part[lamp] = tags[lamp]
            fixed = fixed_matrix(selected | part, baseline=False)
            axis = inverse3(fixed.astype('d')).sum(1)
            if not np.isfinite(axis).all() or np.min(axis) <= 0:
                continue
            if fm in tags:
                try:
                    f = values(tags,fm)
                    if _usable_matrix(f) and np.min(f.reshape(3,3).sum(1)) > 0:
                        part[fm] = tags[fm]
                except ERRORS:
                    pass
            good.append(part)
        except ERRORS:
            continue
    if not good:
        return None
    for part in good:
        selected.update(part)
    fixed = fixed_matrix(selected)
    if not np.isfinite(fixed).all():
        return None
    display = None
    if selected.keys() & LIGHT:
        # A broken optional forward matrix must not displace an intact native CM.
        lights = [_light(selected)]
        alternate = _light(adc)
        if alternate and not all(selected.get(k) is v for k,v in alternate.items()):
            # An invalid source white point does not invalidate the native CM.
            # Try the converter's white point, never its competing forward matrix.
            lights.append(alternate)
        base = {k:v for k,v in selected.items() if k not in LIGHT}
        for light in lights:
            for candidate in (base, {k:v for k,v in base.items() if k not in (50964,50965,52532)}):
                attempt = candidate | light
                try:
                    transform = working_matrix(attempt)[0]
                    if _usable_matrix(transform):
                        selected,display = attempt,transform
                        break
                except ERRORS:
                    continue
            if display is not None:
                break
    label = {'raw':'原始 RAW', 'embedded':'DNG 内嵌原机', 'adc':'ADC 回退'}[source]
    used = [str(i+1) for i,(cm,*_) in enumerate(SLOTS) if cm in selected]
    detail = label+' · ColorMatrix '+ '/'.join(used)
    return Profile(source,selected,fixed,display,detail)


def original_profile(path, adc=None):
    try:
        with np.errstate(divide='raise',invalid='raise',over='raise'):
            for name,tags in _original(Path(path)):
                try:
                    chosen = _profile(name,tags,adc if adc is not None else tags)
                    if chosen is not None:
                        return chosen
                except ERRORS:
                    continue
    except ERRORS:
        pass
    return None


def resolve(path, template, root, raw):
    """Resolve once before releasing the source or the ADC temporary file."""
    path,template = Path(path),Path(template)
    adc = fields(root,raw)
    with np.errstate(divide='raise',invalid='raise',over='raise'):
        if path != template:
            chosen = original_profile(path, adc)
            if chosen is not None:
                return chosen
        elif not _is_adobe(root,adc):
            try:
                chosen = _profile(_label(adc),adc,adc)
                if chosen is not None:
                    return chosen
            except ERRORS:
                pass
        for tags in _alternates(template,root,adc):
            try:
                chosen = _profile('embedded',tags,adc)
                if chosen is not None:
                    return chosen
            except ERRORS:
                continue
        chosen = _profile('adc',adc,adc)
        if chosen is None:
            raise ValueError('原始 RAW 和 ADC 均没有可用的三通道相机色彩矩阵。')
        return chosen
