p='D:/neverhood-hd/repo/neverhood-hd/tools/bake.py'; t=open(p).read()
def r(a,b):
    global t; assert t.count(a)==1,(t.count(a),a); t=t.replace(a,b)
a=t.index('ROOM = 0x4086520E'); b=t.index('def klaymen_animations')
t=t[:a]+'''ROOM = 0x4086520E
CURSOR = 0x6520A400
# The pieces of the first room, back to front: (hash, x, y, flipped). Sprites know their own position.
PIECES = [
    (0xC68C2299, 320, 240, False),  # Window
    (0x15288120, None, None, False),  # Pressed button
    (0x8C066150, None, None, False),  # Window frame
    (0x624C0498, 726, 440, False),  # Door
    (0x022C90D4, 547, 206, False),  # Hammer
    (0x809861A6, None, None, False),
    (0x04A98C36, 150, 433, True),  # Lever
    (0x89C03848, None, None, False),
    (0x2080A3A8, None, None, False),
]
SHADOW = 64  # Klaymen uses the colors 1-63 in every room, 64 is his shadow


'''+t[b:]
a=t.index('def masks('); b=t.index('def upscale(')
t=t[:a]+'''def fill_outside(image, solid):
    """Continues the colors smoothly outside of the mask, so the upscaler sees neither a halo nor streaks."""
    nearest = distance_transform_edt(~solid, return_indices=True)[1]
    image = image[nearest[0], nearest[1]].astype(np.float32)
    smooth = cv2.GaussianBlur(image, (0, 0), 2)
    return np.where(solid[..., None], image, smooth).round().astype(np.uint8)


def clean_outline(image, solid):
    """Removes the olive fringe which the original green screen left around Klaymen."""
    image = image.astype(np.float32)
    depth = distance_transform_edt(solid)
    b, g, r = image[..., 0], image[..., 1], image[..., 2]
    light = image.mean(2)
    olive = (g > 0.78 * r) & (g > 1.15 * b)
    # Replace fringe pixels which are darker than what's behind them
    inner = depth > 1.5
    if inner.any():
        nearest = distance_transform_edt(~inner, return_indices=True)[1]
        inside = image[nearest[0], nearest[1]]
        fringe = solid & ~inner & olive & (light < 0.9 * inside.mean(2))
        image[fringe] = 0.15 * image[fringe] + 0.85 * 0.88 * inside[fringe]
    # Then take the green out of the shading next to the outline
    strength = np.clip((4.5 - depth) / 2.5, 0, 1) * solid
    limit = np.minimum(image[..., 1], 0.5 * (image[..., 0] + image[..., 2]) + 0.04 * image[..., 2])
    image[..., 1] += (limit - image[..., 1]) * strength
    return image.round().astype(np.uint8)


def soften(image):
    return cv2.addWeighted(image, 0.5, dedither(image), 0.5, 0)


def prepare(work, colors, item):
    """Writes the upscaler's input and returns its name, which depends on the content."""
    pixels, kind, context = item['pixels'], item['kind'], item['context']
    if kind == 'piece':
        image = context
    else:
        image = np.ascontiguousarray(np.pad(colors[pixels][..., ::-1], ((PAD, PAD), (PAD, PAD), (0, 0)), 'edge'))
        if kind != 'room':
            solid = np.pad((pixels > 0) & ((pixels != SHADOW) | (kind != 'klaymen')), PAD)
            if solid.any():
                if kind == 'klaymen':
                    image = clean_outline(image, solid)
                image = fill_outside(image, solid)
    image = soften(image)
    name = hashlib.md5(image.tobytes() + repr((image.shape, item['model'])).encode()).hexdigest()[:16]
    path = f'{work}/in/{name}.png'
    if not os.path.exists(path):
        cv2.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return name


def enlarge_mask(mask, blur, mode='constant'):
    mask = cv2.GaussianBlur(np.pad(mask, PAD, mode).astype(np.float32), (0, 0), blur)
    mask = cv2.resize(mask, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    border = SCALE * PAD
    return np.clip((mask - 0.5) * 3.5 + 0.5, 0, 1)[border:-border, border:-border]


def smooth_outline(mask):
    """Rounds off the pixel steps of an outline, but keeps parts which are too thin for that."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    solid = np.pad(mask, PAD).astype(np.uint8)
    thin = solid & ~cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_OPEN, kernel), np.ones((3, 3), np.uint8))
    thin = cv2.dilate(thin, np.ones((3, 3), np.uint8))[PAD:-PAD, PAD:-PAD] & mask
    return np.maximum(enlarge_mask(mask, 1.25), enlarge_mask(mask, 0.7) * enlarge_mask(thin, 1.0))


def pack(work, out, colors, item):
    pixels, kind = item['pixels'], item['kind']
    border = SCALE * PAD
    image = cv2.imread(f"{work}/up/{item['input']}.png")[border:-border, border:-border].astype(np.float32)
    height, width = pixels.shape
    if kind == 'room':
        alpha = np.ones(image.shape[:2], np.float32)
    elif kind == 'piece':
        # Pieces may be cut off by their bounding box, don't fade them out there
        alpha = enlarge_mask(pixels > 0, 0.7, 'edge')
    elif kind == 'cursor':
        alpha = enlarge_mask(pixels > 0, 0.7)
    else:
        a = smooth_outline((pixels > 0) & (pixels != SHADOW))
        s = enlarge_mask(pixels == SHADOW, 0.7) * (1 - a)
        alpha = a + s
        shadow_color = colors[SHADOW][::-1].astype(np.float32)
        image = (image * a[..., None] + shadow_color * s[..., None]) / np.maximum(alpha, 1e-3)[..., None]
    bgra = np.dstack([image, alpha * 255]).clip(0, 255).round().astype(np.uint8)
    bgra[bgra[..., 3] == 0] = 0
    data = b'NHD1' + struct.pack('<HH', width, height) + bgra.tobytes()
    with open(f"{out}/{item['name']}.hdz", 'wb') as f:
        f.write(gzip.compress(data, 1, mtime=0))


def room_pieces(game, colors):
    """Yields (hash, frame, pixels, context). The context is the piece in its place in the room, with a border."""
    behind = blb.bitmap(game.load(ROOM)[1])[0]
    for file_hash, x, y, flipped in PIECES:
        data = game.load(file_hash)[1]
        if x is None:
            frames = [(*struct.unpack_from('<hh', data, 6), blb.bitmap(data)[0])]
        else:
            frames = []
            for (dx, dy), pixels in zip(blb.frame_offsets(data, file_hash), blb.animation(data, file_hash)):
                left = x - dx - pixels.shape[1] + 1 if flipped else x + dx
                frames.append((left, y + dy, pixels[:, ::-1] if flipped else pixels))
        first = None
        for frame, (left, top, pixels) in enumerate(frames):
            room = np.pad(behind, 256, 'edge')
            height, width = pixels.shape
            area = room[top + 256:top + 256 + height, left + 256:left + 256 + width]
            area[pixels > 0] = pixels[pixels > 0]
            if first is None:
                first = room[256:-256, 256:-256]
            context = room[top + 256 - PAD:top + 256 + height + PAD, left + 256 - PAD:left + 256 + width + PAD]
            if flipped:
                context, pixels = context[:, ::-1], pixels[:, ::-1]
            yield file_hash, frame, pixels.copy(), np.ascontiguousarray(colors[context][..., ::-1])
        if file_hash != 0x15288120:  # The pressed button is normally hidden
            behind = first


'''+t[b:]
a=t.index('    items, index = {}, []'); b=t.index("    with open(f'{out}/palette.bin'")
t=t[:a]+'''    items, index = {}, []

    def add(file_hash, frame, pixels, kind, context=None):
        content = pixels.tobytes() + repr((pixels.shape, kind)).encode()
        if context is not None:
            content += context.tobytes()
        name = hashlib.md5(content).hexdigest()[:16]
        items.setdefault(name, dict(name=name, pixels=pixels, kind=kind, context=context, model=args.model))
        index.append(f'{file_hash:08X} {frame} {name}')

    add(ROOM, 0, blb.bitmap(game.load(ROOM)[1])[0], 'room')
    add(CURSOR, 0, blb.bitmap(game.load(CURSOR)[1])[0], 'cursor')
    for file_hash, frame, pixels, context in room_pieces(game, colors):
        add(file_hash, frame, pixels, 'piece', context)
    for file_hash in klaymen_animations():
        if file_hash in game.entries and file_hash not in [p[0] for p in PIECES]:
            for frame, pixels in enumerate(blb.animation(game.load(file_hash)[1], file_hash)):
                add(file_hash, frame, pixels, 'klaymen')

    print(f'{len(index)} frames, {len(items)} unique images')
    images = list(items.values())
    with ProcessPoolExecutor(6) as pool:
        for item, name in zip(images, pool.map(functools.partial(prepare, work, colors), images, chunksize=16)):
            item['input'] = name
        upscale(work, args, sorted({item['input'] for item in images}))
        list(pool.map(functools.partial(pack, work, out, colors), images, chunksize=8))
    keep = {item['name'] for item in images}
    for path in glob.glob(f'{out}/*.hdz'):
        if os.path.basename(path)[:-4] not in keep:
            os.remove(path)
    with open(f'{out}/index.txt', 'w', newline='\\n') as f:
        f.write('\\n'.join(index) + '\\n')
'''+t[b:]
open(p,'w',newline='\n').write(t)
q=p.replace('bake.py','blb.py'); u=open(q).read()
u+='''

def frame_offsets(data, file_hash):
    """Returns the (x, y) drawing offsets of an animation's frames."""
    count, info = struct.unpack_from('<HH', data)
    for i in range(count):
        h, frame_count, start = struct.unpack_from('<IHH', data, 12 + 8 * i)
        if h == file_hash:
            return [struct.unpack_from('<hh', data, info + start + 32 * k + 6) for k in range(frame_count)]
    return []
'''
open(q,'w',newline='\n').write(u)
