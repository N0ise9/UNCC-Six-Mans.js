// Original procedural models. Field units, +Z up, +X towards the nose.
import * as THREE from "three";

const vec = (x, y, z) => new THREE.Vector3(x, y, z);
const rgb = color => new THREE.Color(color);
const pi = Math.PI;

// Bake the primitives, trim and hand-shaped panels into one draw per finish.
// The resulting meshes have no geometry, texture or material dependencies.
class Surface {
  constructor() {
    this.positions = [];
    this.normals = [];
    this.colors = [];
  }
  point(v, n, c) {
    this.positions.push(v.x, v.y, v.z);
    this.normals.push(n.x, n.y, n.z);
    this.colors.push(c.r, c.g, c.b);
  }
  triangle(a, b, c, color) {
    const normal = b.clone().sub(a).cross(c.clone().sub(a)).normalize();
    for (const v of [a, b, c]) this.point(v, normal, color);
  }
  panel(color, a, b, c, d) {
    const paint = rgb(color);
    this.triangle(a, b, c, paint);
    this.triangle(a, c, d, paint);
  }
  primitive(geometry, color, x, y, z, rx = 0, ry = 0, rz = 0) {
    const paint = rgb(color), position = vec(0, 0, 0), normal = vec(0, 0, 0);
    geometry.rotateX(rx).rotateY(ry).rotateZ(rz).translate(x, y, z);
    const { index, attributes } = geometry;
    for (let i = 0; i < index.count; i++) {
      const j = index.getX(i);
      this.point(position.fromBufferAttribute(attributes.position, j),
        normal.fromBufferAttribute(attributes.normal, j), paint);
    }
    geometry.dispose();
  }
  box(color, x, y, z, dx, dy, dz, ry = 0, rz = 0) {
    this.primitive(new THREE.BoxGeometry(dx, dy, dz), color, x, y, z, 0, ry, rz);
  }
  attach(group, name, material) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(this.positions, 3));
    geometry.setAttribute("normal", new THREE.Float32BufferAttribute(this.normals, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(this.colors, 3));
    material.vertexColors = true;
    const mesh = new THREE.Mesh(geometry, material);
    mesh.name = name;
    group.add(mesh);
  }
}

// Join chamfered YZ sections from tail to nose. The upper shoulders and
// lower sills have independent widths, giving the body its flared sides.
function hull(surface, color, sections) {
  const loops = sections.map(([x, width, roof, floor, inset, chamfer]) => [
    [width - inset, roof], [inset - width, roof],
    [-width, roof - chamfer], [-width, floor + 3],
    [4 - width, floor], [width - 4, floor],
    [width, floor + 3], [width, roof - chamfer]
  ].map(([y, z]) => vec(x, y, z)));
  for (let k = 1; k < loops.length; k++) {
    const a = loops[k - 1], b = loops[k];
    for (let i = 0; i < a.length; i++) {
      const j = (i + 1) % a.length;
      surface.panel(color, a[i], a[j], b[j], b[i]);
    }
  }
  for (const loop of [loops[0].slice().reverse(), loops.at(-1)]) {
    for (let i = 2; i < loop.length; i++)
      surface.triangle(loop[0], loop[i - 1], loop[i], rgb(color));
  }
}

const graphite = 0x182335, rubber = 0x101826, alloy = 0xb6cfdf;

function wheel(matte, metal, color, x, sign) {
  const z = -22.75;
  const drum = (surface, paint, radius, y, width) =>
    surface.primitive(new THREE.CylinderGeometry(radius, radius, width, 24),
      paint, x, sign * y, z);
  drum(matte, rubber, 15, 36, 12);
  drum(matte, 0x263040, 12.7, 42, .6);
  drum(metal, alloy, 10.2, 42.4, .5);
  drum(matte, 0x0b1220, 8.8, 42.7, .4);
  for (let i = 0; i < 5; i++) {
    const a = i * 2 * pi / 5;
    metal.box(alloy, x + 5 * Math.cos(a), sign * 43, z + 5 * Math.sin(a),
      8.4, .4, 2.1, -a + .18);
  }
  drum(metal, color, 3.2, 43, .68);
  // A machined inner rim remains visible during a roll.
  drum(metal, 0x526477, 8.6, 29.7, .8);
}

/** Origin is the center of the collision box. The tires extend below it
 * to the rolling surface, 37.75 units below the center at normal ride height. */
export function vehicle(color) {
  const group = new THREE.Group();
  group.name = "Circuit car";
  const paint = new Surface(), matte = new Surface(), glass = new Surface(), lamps = new Surface();
  const body = rgb(color), shade = body.clone().multiplyScalar(.53);
  const edge = body.clone().lerp(rgb(0xffffff), .30);
  const white = 0xecf7ff;
  const half = 120.50738 / 2, width = 86.69941 / 2, height = 38.659073 / 2;
  hull(paint, body, [
    [-57, 33, 1, -15, 7, 5], [-43, 41, 5, -16, 8, 7],
    [-21, 39, 3, -16, 8, 5], [12, 38, 2, -16, 8, 5],
    [36, 41, 1, -16, 7, 5], [54, 37, -3, -16, 7, 5],
    [59, 31, -6, -15, 6, 4]
  ]);
  hull(matte, graphite, [
    [-58, 34, -11, -height, 4, 2], [-47, 39, -10, -height, 4, 2],
    [42, 39, -12, -height, 5, 2], [59.8, 35, -13, -height, 5, 1]
  ]);

  // Tinted wraparound canopy, narrow pillars, high-contrast roof. The
  // arrowhead looks forward even in the overhead view at midfield.
  hull(glass, 0x112a43, [
    [-40, 29, 6, -3, 5, 4], [-23, 31, 18, -4, 10, 13],
    [3, 31, 18, -4, 10, 13], [27, 28, 3, -6, 4, 4]
  ]);
  paint.box(body, -10, 0, 18, 26.8, 43, 1.4);
  glass.panel(0x264e69, vec(5, 20, 16.9), vec(5, -20, 16.9),
    vec(23, -22, 5.65), vec(23, 22, 5.65));
  for (const s of [-1, 1]) {
    const sidePanel = (surface, tint, a, b, c, d) => {
      const points = [a, b, c, d].map(([x, y, z]) => vec(x, s * y, z));
      surface.panel(tint, ...(s > 0 ? points : points.reverse()));
    };
    // Window frames and rear quarter panels.
    sidePanel(paint, body, [-30, 31, 3.8], [-23.5, 21.8, 18.8],
      [-18, 21.8, 18.8], [-22.5, 31.7, 3.8]);
    sidePanel(paint, body, [19, 30, 3], [1, 21, 19], [4, 21, 19], [27, 29, 2]);
    sidePanel(matte, graphite, [-12, 31.5, 4], [-12, 21.7, 18.5],
      [-10, 21.7, 18.5], [-10, 31.5, 4]);
    // Roof chevron. Mirror the winding so both halves face up.
    const under = height - .31;
    sidePanel(matte, graphite, [3, 0, under], [-10, 18, under],
      [-23, 18, under], [-10, 0, under]);
    sidePanel(lamps, white, [.7, 0, height], [-10.8, 16, height],
      [-19.4, 16, height], [-7.9, 0, height]);
    // Two side intakes, a contrast stripe and an outward-raked sill.
    sidePanel(matte, rubber, [-19, 39.6, -12], [-17, 39.6, -3], [-4, 39.5, -3], [2, 39.5, -12]);
    sidePanel(paint, white, [-8, 39.8, -12], [-3, 39.8, -3], [2, 39.8, -3], [-3, 39.8, -12]);
    paint.box(body, -1, s * 40, -15, 44, 5, 4);
    paint.box(edge, -1, s * 42.5, -14, 40, .5, 1.6);
    // Distinct front and rear haunches over all four wheels.
    for (const x of [-36, 36]) {
      wheel(matte, paint, body, x, s);
      paint.box(shade, x, s * (width - 2.5), -7, 31, 5, 4);
      paint.box(body, x, s * 38.5, -3.6, 29, 8, 4);
      paint.box(edge, x, s * 37.5, -1.4, 23, 2.4, 1.2);
    }
    // Nose scoops, hood louvres and ice-white running lights.
    paint.box(shade, 39, s * 13, .52, 21, 10, 1.05, .17);
    for (let i = 0; i < 3; i++)
      matte.box(graphite, 33 + i * 5, s * 13, 2.12 - i * .86, 1.9, 8, .45, .17);
    matte.box(graphite, 55, s * 23, -5, 8, 16, 3, .43);
    lamps.box(0xe2fcff, 56.3, s * 23, -4, 5.9, 13.4, 1.5, .43);
    lamps.box(0xbaefff, 59.4, s * 23, -8.3, .8, 13, 1.9);
    // Spoiler stanchions, end plates and rear brake lamps.
    matte.box(graphite, -49, s * 24, 8, 4, 3, 15, -.28);
    paint.box(body, -52, s * 39, 14, 14, 2.8, 7.5, .1);
    matte.box(rubber, -57.7, s * 23, -5.8, 1.6, 17, 6.2);
    lamps.box(0xff3245, -58.9, s * 23, -5, 1.2, 14.2, 2.8);
    lamps.box(0xff5a42, -58.8, s * 28, -7, 1, 4, 2.9);
    matte.box(graphite, -59, s * 24, -15.2, 2 * (half - 59), 18, 6);
    for (const y of [18, 23, 28]) paint.box(shade, -56, s * y, -16, 8, 1.5, 5.5);
    // Twin rocket nozzles inset into the rear diffuser.
    for (const [surface, tint, x, radius, length] of [
      [paint, alloy, -57.8, 6.8, 2.7], [matte, 0x070a12, -59.35, 5.6, 1],
      [lamps, 0xff9833, -59.96, 3.8, .36], [matte, 0x402133, -60.14, 2.8, .16]
    ]) surface.primitive(new THREE.CylinderGeometry(radius, radius, length, 16),
      tint, x, s * 8, -8.8, 0, 0, pi / 2);
    // Underside rails and brake cooling fins show roll and yaw in the air.
    paint.box(shade, -1, s * 24, -height, 85, 5, .8);
    for (const x of [-37, 35]) matte.box(0x435064, x, s * 23, -20.5, 5, 16, 5);
  }
  paint.box(body, -52, 0, 14.6, 14, 78, 3.3, .1);
  paint.box(white, -57.5, 0, 16.8, 2.5, 77, .7, .1);
  matte.box(rubber, 59.4, 0, -11.2, 1.5, 24, 6.4);
  paint.box(alloy, 60, 0, -11.1, 2 * (half - 60), 21, .7);
  paint.box(body, 59.9, 0, -17.4, 2 * (half - 59.9), 63, 1.7);
  matte.box(0x0a111e, -8, 0, -19.5, 69, 29, 1.7);
  for (const x of [-35, -27, -19, -11, -3]) matte.box(0x465164, x, 0, -20.8, 2, 25, 1);
  paint.box(body, 18, 0, -20.5, 14, 15, 1.5);
  paint.attach(group, "Coachwork", new THREE.MeshStandardMaterial({ metalness: .25, roughness: .33 }));
  matte.attach(group, "Running gear", new THREE.MeshStandardMaterial({ metalness: .06, roughness: .68 }));
  glass.attach(group, "Canopy", new THREE.MeshStandardMaterial({ metalness: .36, roughness: .18 }));
  lamps.attach(group, "Lights and markings", new THREE.MeshBasicMaterial({ toneMapped: false }));
  return group;
}

// Truncate an icosahedron at thirds. The twelve original vertices become
// pentagons and every triangular face gives one six-sided panel.
function panels() {
  const phi = (1 + Math.sqrt(5)) / 2;
  const vertices = [], faces = [];
  for (const i of [-1, 1]) for (const j of [-phi, phi])
    vertices.push(vec(0, i, j), vec(i, j, 0), vec(j, 0, i));
  const adjacent = (a, b) => Math.abs(a.distanceToSquared(b) - 4) < 1e-6;
  const cut = (a, b) => a.clone().lerp(b, 1 / 3).normalize();
  vertices.forEach((a, i) => {
    faces.push(vertices.filter(b => adjacent(a, b)).map(b => cut(a, b)));
    for (let j = i + 1; j < vertices.length; j++) {
      const b = vertices[j];
      if (!adjacent(a, b)) continue;
      for (const c of vertices.slice(j + 1)) {
        if (adjacent(a, c) && adjacent(b, c))
          faces.push([cut(a, b), cut(b, a), cut(b, c), cut(c, b), cut(c, a), cut(a, c)]);
      }
    }
  });
  return faces;
}

function stitch(shell, lights, corners) {
  const dark = corners.length === 5;
  const center = corners.reduce((p, v) => p.add(v), vec(0, 0, 0)).normalize();
  const tangent = center.clone().cross(corners[0]).normalize();
  const bitangent = center.clone().cross(tangent);
  const angle = v => Math.atan2(v.dot(bitangent), v.dot(tangent));
  corners.sort((a, b) => angle(a) - angle(b));
  const rim = [];
  corners.forEach((v, i) => {
    const next = corners[(i + 1) % corners.length];
    for (let j = 0; j < 4; j++) rim.push(v.clone().lerp(next, j / 4));
  });
  const flat = dark ? 0x17253e : 0xf2f8ff;
  // Radius steps create a smooth crown and a rolled lip at the seam. The
  // amber insert and its dark center make spin easier to follow up close.
  const bands = [
    ...(dark ? [[.13, 91, 0x0b1426], [.21, 91.25, 0xffc44e, lights]] : []),
    [.4, 91.25, flat], [.7, 91.25, flat], [.9, 91.25, flat],
    [.935, 90.92, dark ? 0x35455d : 0xc5d4e2],
    [.966, 89, dark ? 0x101c2b : 0x8c9fb0]
  ];
  let inner = null;
  for (const [amount, radius, tint, surface = shell] of bands) {
    const paint = rgb(tint);
    const outer = rim.map(edge => {
      const axis = center.clone().lerp(edge, amount).normalize();
      const normal = axis.clone();
      if (amount > .9) normal.lerp(center, amount > .95 ? -1.7 : -.6).normalize();
      return [axis.multiplyScalar(radius), normal];
    });
    for (let i = 0; i < outer.length; i++) {
      const j = (i + 1) % outer.length;
      const a = inner ? inner[i] : [center.clone().multiplyScalar(radius), center];
      surface.point(...a, paint);
      surface.point(...outer[i], paint);
      surface.point(...outer[j], paint);
      if (inner) {
        surface.point(...a, paint);
        surface.point(...outer[j], paint);
        surface.point(...inner[j], paint);
      }
    }
    inner = outer;
  }
}

/** 91.25-unit rolling radius. All of the panels and seams rotate with the ball. */
export function football() {
  const group = new THREE.Group();
  group.name = "Match ball";
  const shell = new Surface(), lights = new Surface();
  shell.primitive(new THREE.SphereGeometry(89.55, 48, 32), 0x0c1524, 0, 0, 0);
  for (const corners of panels()) stitch(shell, lights, corners);
  shell.attach(group, "Stitched shell", new THREE.MeshStandardMaterial({ metalness: .08, roughness: .47 }));
  lights.attach(group, "Spin markers", new THREE.MeshBasicMaterial({ toneMapped: false }));
  return group;
}
