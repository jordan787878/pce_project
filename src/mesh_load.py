import numpy as np
import trimesh as trm

def load_file(filepath: str, units_scale: float) -> trm.Trimesh:
    with open(filepath, 'r') as f:
        text = f.read()

    vertex_lines = []
    face_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped[0] == '#':
            continue
        parts = stripped.split(None, 1)   # split on first run of whitespace, max 1 split
        if len(parts) < 2:
            continue
        tag, rest = parts
        if tag == 'v':
            vertex_lines.append(rest)
        elif tag == 'f':
            face_lines.append(rest)

    # vertices - unchanged, single bulk parse
    vertex_blob = ' '.join(vertex_lines)
    vertices = np.array(vertex_blob.split(), dtype=np.float64).reshape(-1, 3)

    first_tokens = face_lines[0].split()
    verts_per_face = len(first_tokens)
    numbers_per_vertex_ref = len(first_tokens[0].replace('/', ' ').split())

    face_blob = ' '.join(face_lines).replace('/', ' ')
    flat = np.array(face_blob.split(), dtype=np.int64)

    width = verts_per_face * numbers_per_vertex_ref
    faces = flat.reshape(-1, width)[:, 0::numbers_per_vertex_ref] - 1

    return trm.Trimesh(vertices=vertices, faces=faces).apply_scale(units_scale)