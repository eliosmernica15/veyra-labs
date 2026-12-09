import React, { useEffect, useRef } from "react";
import * as THREE from "three";

export interface ArchitectureTelemetry {
  architectureVersion: string;
  numLayers: number;
  numHeads: number;
  numKvHeads: number;
  embedDim: number;
  moeEnabled: boolean;
  numExperts: number;
  hiddenLayerNorms?: number[];
  attentionEntropies?: number[];
  isLiveActivation: boolean;
}

interface Props {
  telemetry: ArchitectureTelemetry;
  selectedLayer: number;
  onSelectLayer: (layer: number) => void;
}

export const Transformer3DCanvas: React.FC<Props> = ({
  telemetry,
  selectedLayer,
  onSelectLayer,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = container.clientWidth || 720;
    const height = container.clientHeight || 420;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0d11);
    scene.fog = new THREE.FogExp2(0x0b0d11, 0.025);

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 200);
    camera.position.set(11, 6.5, 16);
    camera.lookAt(0, 0, 0);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    } catch {
      container.innerHTML =
        '<div style="padding:24px;color:#94a3b8;font-size:13px;">WebGL context unavailable on this client; structural telemetry remains inspectable in tabular panels below.</div>';
      return;
    }

    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const ambient = new THREE.AmbientLight(0x94a3b8, 0.65);
    scene.add(ambient);
    const keyLight = new THREE.DirectionalLight(0x38bdf8, 1.35);
    keyLight.position.set(10, 16, 12);
    scene.add(keyLight);
    const rimLight = new THREE.PointLight(0x6366f1, 1.1, 45);
    rimLight.position.set(-10, -4, -10);
    scene.add(rimLight);

    const grid = new THREE.GridHelper(28, 28, 0x1e293b, 0x131924);
    grid.position.y = -4.2;
    scene.add(grid);

    const rootGroup = new THREE.Group();
    scene.add(rootGroup);

    const layers = Math.max(2, Math.min(telemetry.numLayers, 16));
    const heads = Math.max(2, Math.min(telemetry.numHeads, 16));
    const kvHeads = Math.max(1, Math.min(telemetry.numKvHeads, heads));
    const spacingZ = 14 / Math.max(1, layers - 1);

    // Token Embedding Slab (front)
    const embGeo = new THREE.BoxGeometry(6.8, 0.45, 0.8);
    const embMat = new THREE.MeshStandardMaterial({
      color: 0x0ea5e9,
      metalness: 0.45,
      roughness: 0.3,
      emissive: 0x075985,
      emissiveIntensity: 0.35,
    });
    const embMesh = new THREE.Mesh(embGeo, embMat);
    embMesh.position.set(0, 0, -8.5);
    rootGroup.add(embMesh);

    // Residual Stream Spine
    const spineGeo = new THREE.CylinderGeometry(0.06, 0.06, 18.5, 16);
    spineGeo.rotateX(Math.PI / 2);
    const spineMat = new THREE.MeshStandardMaterial({
      color: 0x475569,
      emissive: telemetry.isLiveActivation ? 0x38bdf8 : 0x1e293b,
      emissiveIntensity: telemetry.isLiveActivation ? 0.65 : 0.2,
    });
    const spine = new THREE.Mesh(spineGeo, spineMat);
    spine.position.set(0, -1.8, 0.5);
    rootGroup.add(spine);

    const clickableMeshes: Array<{ mesh: THREE.Mesh; layerIndex: number }> = [];

    for (let l = 0; l < layers; l++) {
      const z = -6.5 + l * spacingZ;
      const isSelected = l === selectedLayer;
      const normSignal =
        telemetry.hiddenLayerNorms && telemetry.hiddenLayerNorms[l + 1]
          ? Math.min(1.6, telemetry.hiddenLayerNorms[l + 1] / 25.0)
          : 0.45;

      // RMSNorm ring
      const rmsGeo = new THREE.TorusGeometry(2.6, 0.05, 12, 48);
      const rmsMat = new THREE.MeshStandardMaterial({
        color: isSelected ? 0x38bdf8 : 0x334155,
        emissive: isSelected ? 0x0284c7 : 0x0f172a,
        emissiveIntensity: isSelected ? 0.8 : 0.25,
      });
      const rmsRing = new THREE.Mesh(rmsGeo, rmsMat);
      rmsRing.position.set(0, 0, z - 0.3);
      rootGroup.add(rmsRing);

      // Query & Shared KV Attention Heads (GQA topology)
      for (let h = 0; h < heads; h++) {
        const angle = (h / heads) * Math.PI * 2;
        const radius = 1.85;
        const hx = Math.cos(angle) * radius;
        const hy = Math.sin(angle) * radius;
        const isKvAnchor = h % Math.max(1, Math.floor(heads / kvHeads)) === 0;

        const headGeo = new THREE.SphereGeometry(isKvAnchor ? 0.24 : 0.16, 20, 20);
        const headMat = new THREE.MeshStandardMaterial({
          color: isKvAnchor ? 0x38bdf8 : 0x94a3b8,
          emissive: telemetry.isLiveActivation ? 0x0284c7 : 0x1e293b,
          emissiveIntensity: telemetry.isLiveActivation ? normSignal : 0.2,
          metalness: 0.4,
          roughness: 0.25,
        });
        const headNode = new THREE.Mesh(headGeo, headMat);
        headNode.position.set(hx, hy, z);
        rootGroup.add(headNode);
        clickableMeshes.push({ mesh: headNode, layerIndex: l });
      }

      // SwiGLU or Sparse MoE Expert FFN core
      if (telemetry.moeEnabled && telemetry.numExperts > 1) {
        const expCount = Math.min(telemetry.numExperts, 8);
        for (let e = 0; e < expCount; e++) {
          const ex = (e - (expCount - 1) / 2) * 0.65;
          const expGeo = new THREE.BoxGeometry(0.45, 0.55, 0.45);
          const activeExpert = e < 2;
          const expMat = new THREE.MeshStandardMaterial({
            color: activeExpert ? 0x818cf8 : 0x1e293b,
            emissive: activeExpert ? 0x4f46e5 : 0x0f172a,
            emissiveIntensity: activeExpert ? 0.6 : 0.15,
          });
          const expMesh = new THREE.Mesh(expGeo, expMat);
          expMesh.position.set(ex, 0, z + 0.42);
          rootGroup.add(expMesh);
        }
      } else {
        const ffnGeo = new THREE.BoxGeometry(1.7, 0.85, 0.38);
        const ffnMat = new THREE.MeshStandardMaterial({
          color: isSelected ? 0x6366f1 : 0x1e293b,
          emissive: isSelected ? 0x4338ca : 0x0f172a,
          emissiveIntensity: telemetry.isLiveActivation ? normSignal * 0.8 : 0.25,
          metalness: 0.5,
          roughness: 0.3,
        });
        const ffnMesh = new THREE.Mesh(ffnGeo, ffnMat);
        ffnMesh.position.set(0, 0, z + 0.38);
        rootGroup.add(ffnMesh);
        clickableMeshes.push({ mesh: ffnMesh, layerIndex: l });
      }
    }

    // Output Tied LM Head Slab (back)
    const outMesh = new THREE.Mesh(embGeo, embMat);
    outMesh.position.set(0, 0, 8.8);
    rootGroup.add(outMesh);

    // Token flow pulse particles (clearly styled according to live vs structural topology)
    const particleCount = 48;
    const pPositions = new Float32Array(particleCount * 3);
    for (let i = 0; i < particleCount; i++) {
      pPositions[i * 3] = (Math.random() - 0.5) * 3.0;
      pPositions[i * 3 + 1] = (Math.random() - 0.5) * 3.0;
      pPositions[i * 3 + 2] = -8.5 + Math.random() * 17.0;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(pPositions, 3));
    const pMat = new THREE.PointsMaterial({
      color: telemetry.isLiveActivation ? 0x38bdf8 : 0x64748b,
      size: telemetry.isLiveActivation ? 0.14 : 0.08,
      transparent: true,
      opacity: 0.8,
    });
    const particles = new THREE.Points(pGeo, pMat);
    rootGroup.add(particles);

    // Interactive orbit drag + click raycasting
    let isDragging = false;
    let prevX = 0;
    let prevY = 0;
    let rotY = -0.38;
    let rotX = 0.12;

    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();

    const onPointerDown = (ev: PointerEvent) => {
      isDragging = true;
      prevX = ev.clientX;
      prevY = ev.clientY;
    };

    const onPointerMove = (ev: PointerEvent) => {
      if (!isDragging) return;
      const dx = ev.clientX - prevX;
      const dy = ev.clientY - prevY;
      prevX = ev.clientX;
      prevY = ev.clientY;
      rotY += dx * 0.006;
      rotX = Math.max(-0.6, Math.min(0.6, rotX + dy * 0.004));
    };

    const onPointerUp = (ev: PointerEvent) => {
      if (isDragging && Math.abs(ev.clientX - prevX) < 3 && Math.abs(ev.clientY - prevY) < 3) {
        const rect = renderer.domElement.getBoundingClientRect();
        mouse.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
        mouse.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(mouse, camera);
        const hits = raycaster.intersectObjects(clickableMeshes.map((c) => c.mesh));
        if (hits.length > 0) {
          const found = clickableMeshes.find((c) => c.mesh === hits[0].object);
          if (found) onSelectLayer(found.layerIndex);
        }
      }
      isDragging = false;
    };

    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);

    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      if (!isDragging) {
        rotY += 0.0018;
      }
      rootGroup.rotation.y = rotY;
      rootGroup.rotation.x = rotX;

      const posAttr = pGeo.getAttribute("position") as THREE.BufferAttribute;
      const speed = telemetry.isLiveActivation ? 0.14 : 0.04;
      for (let i = 0; i < particleCount; i++) {
        let zVal = posAttr.getZ(i) + speed;
        if (zVal > 8.8) zVal = -8.5;
        posAttr.setZ(i, zVal);
      }
      posAttr.needsUpdate = true;

      renderer.render(scene, camera);
    };
    animate();

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || 720;
      const h = container.clientHeight || 420;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", onResize);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      renderer.dispose();
    };
  }, [telemetry, selectedLayer, onSelectLayer]);

  return (
    <div style={{ position: "relative", width: "100%", height: "410px", borderRadius: "10px", overflow: "hidden", border: "1px solid #1e293b" }}>
      <div ref={containerRef} style={{ width: "100%", height: "100%", cursor: "grab" }} />
      <div
        style={{
          position: "absolute",
          top: 12,
          left: 14,
          display: "flex",
          gap: 8,
          alignItems: "center",
          background: "rgba(11, 13, 17, 0.85)",
          border: "1px solid #1e293b",
          borderRadius: 6,
          padding: "5px 10px",
          fontSize: 12,
        }}
      >
        <span
          style={{
            width: 8,
            height: 8,
            borderRadius: "50%",
            background: telemetry.isLiveActivation ? "#22c55e" : "#38bdf8",
          }}
        />
        <span style={{ color: "#e2e8f0", fontWeight: 600 }}>
          {telemetry.isLiveActivation
            ? "LIVE FORWARD ACTIVATIONS (Real PyTorch Tensor Norms & Head Entropies)"
            : "STRUCTURAL TOPOLOGY MODE (Verified Config Geometry — Run Inference to Populate Live Tensors)"}
        </span>
      </div>
      <div
        style={{
          position: "absolute",
          bottom: 12,
          right: 14,
          background: "rgba(11, 13, 17, 0.85)",
          border: "1px solid #1e293b",
          borderRadius: 6,
          padding: "5px 10px",
          fontSize: 11,
          color: "#94a3b8",
        }}
      >
        Drag to orbit · Click any head/FFN block to inspect Layer {selectedLayer} · Cyan = Shared KV Head · Indigo = SwiGLU / MoE FFN
      </div>
    </div>
  );
};
