// Veyra Studio offline viewer. Bundled with Three.js and OrbitControls (MIT).
// Only numeric mesh data produced by the backend is rendered; no remote code.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const host = document.getElementById('viewport');
const notice = document.getElementById('viewer-notice');
try {
  const payload = JSON.parse(document.getElementById('mesh-data').textContent);
  const verts = payload.vertices;
  const faces = payload.triangles;
  if (!Array.isArray(verts) || !Array.isArray(faces) || !verts.length || !faces.length ||
      verts.length > 300000 || faces.length > 100000) throw new Error('Invalid mesh');
  const positions = new Float32Array(verts.flat());
  const indices = new Uint32Array(faces.flat());
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeVertexNormals();
  geometry.computeBoundingSphere();
  const center = geometry.boundingSphere.center;
  const radius = Math.max(geometry.boundingSphere.radius, .001);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x101923);
  const camera = new THREE.PerspectiveCamera(42, 1, radius / 100, radius * 100);
  camera.up.set(0, 0, 1);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  host.appendChild(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.copy(center);
  const reset = () => {
    camera.position.copy(center).add(new THREE.Vector3(radius * 2.4, -radius * 3, radius * 2.2));
    camera.near = radius / 100; camera.far = radius * 100; camera.updateProjectionMatrix();
    controls.target.copy(center); controls.update();
  };
  reset();
  scene.add(new THREE.HemisphereLight(0xc7e4ff, 0x283248, 2.0));
  const key = new THREE.DirectionalLight(0xffffff, 2.0);
  key.position.set(3, -4, 6); scene.add(key);
  const material = new THREE.MeshStandardMaterial({ color: 0x54b5d1, metalness: .18,
                                                    roughness: .48, flatShading: true, side: THREE.DoubleSide });
  scene.add(new THREE.Mesh(geometry, material));
  const grid = new THREE.GridHelper(radius * 5, 20, 0x506b7b, 0x293b49);
  grid.rotation.x = Math.PI / 2;
  grid.position.set(center.x, center.y, center.z - radius);
  scene.add(grid);
  document.getElementById('wire').addEventListener('click', () => {
    material.wireframe = !material.wireframe;
    document.getElementById('wire').textContent = material.wireframe ? 'Solid' : 'Wireframe';
  });
  document.getElementById('reset').addEventListener('click', reset);
  const resize = () => {
    const w = Math.max(host.clientWidth, 1), h = Math.max(host.clientHeight, 1);
    renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(host);
  resize();
  renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
  notice.textContent = 'Drag to orbit · scroll to zoom · right-drag to pan';
} catch (error) {
  notice.textContent = '3D viewer unavailable: ' + String(error.message || error);
}
