import {
  FaceLandmarker,
  HandLandmarker,
  PoseLandmarker,
  FilesetResolver,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const WASM =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";

const video = document.getElementById("webcam");
const canvas = document.getElementById("view");
const ctx = canvas.getContext("2d");

let poseLandmarker;
let faceLandmarker;
let handLandmarker;
let drawingUtils;
let lastVideoTime = -1;

const STYLES = {
  pose: { color: "rgba(94, 234, 212, 0.85)", lineWidth: 2.5 },
  poseJoint: { color: "rgba(94, 234, 212, 1)", radius: 3 },
  face: { color: "rgba(120, 180, 255, 0.35)", lineWidth: 0.8 },
  faceContour: { color: "rgba(200, 220, 255, 0.7)", lineWidth: 1.5 },
  hand: { color: "rgba(251, 191, 36, 0.9)", lineWidth: 2 },
};

function resize() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  canvas.width = w;
  canvas.height = h;
}

function mapLandmarksToCanvas(landmarks) {
  const w = canvas.width;
  const h = canvas.height;
  const vw = video.videoWidth || 1280;
  const vh = video.videoHeight || 720;
  const scale = Math.max(w / vw, h / vh);
  const offsetX = (w - vw * scale) / 2;
  const offsetY = (h - vh * scale) / 2;

  return landmarks.map((lm) => ({
    x: (1 - lm.x) * vw * scale + offsetX,
    y: lm.y * vh * scale + offsetY,
    z: lm.z,
  }));
}

function drawFrame(pose, face, hands) {
  ctx.fillStyle = "#0a0c10";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  if (pose?.length) {
    const mapped = mapLandmarksToCanvas(pose);
    drawingUtils.drawConnectors(
      mapped,
      PoseLandmarker.POSE_CONNECTIONS,
      STYLES.pose
    );
    drawingUtils.drawLandmarks(mapped, STYLES.poseJoint);
  }

  if (face?.length) {
    const mapped = mapLandmarksToCanvas(face);
    drawingUtils.drawConnectors(
      mapped,
      FaceLandmarker.FACE_LANDMARKS_TESSELATION,
      STYLES.face
    );
    drawingUtils.drawConnectors(
      mapped,
      FaceLandmarker.FACE_LANDMARKS_FACE_OVAL,
      STYLES.faceContour
    );
    drawingUtils.drawConnectors(
      mapped,
      FaceLandmarker.FACE_LANDMARKS_LIPS,
      STYLES.faceContour
    );
  }

  if (hands?.landmarks?.length) {
    hands.landmarks.forEach((handLm) => {
      const mapped = mapLandmarksToCanvas(handLm);
      drawingUtils.drawConnectors(
        mapped,
        HandLandmarker.HAND_CONNECTIONS,
        STYLES.hand
      );
      drawingUtils.drawLandmarks(mapped, { ...STYLES.hand, radius: 2.5 });
    });
  }
}

async function initModels() {
  const vision = await FilesetResolver.forVisionTasks(WASM);
  const shared = { runningMode: "VIDEO", baseOptions: { delegate: "GPU" } };

  poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    ...shared,
    baseOptions: {
      ...shared.baseOptions,
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    },
    numPoses: 1,
  });

  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    ...shared,
    baseOptions: {
      ...shared.baseOptions,
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    },
    numFaces: 1,
  });

  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    ...shared,
    baseOptions: {
      ...shared.baseOptions,
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    },
    numHands: 2,
  });

  drawingUtils = new DrawingUtils(ctx);
}

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();
}

function tick() {
  requestAnimationFrame(tick);

  if (!poseLandmarker || video.readyState < 2) return;
  if (lastVideoTime === video.currentTime) return;
  lastVideoTime = video.currentTime;

  const now = performance.now();
  const pose = poseLandmarker.detectForVideo(video, now);
  const face = faceLandmarker.detectForVideo(video, now);
  const hands = handLandmarker.detectForVideo(video, now);

  drawFrame(
    pose.landmarks?.[0] ?? null,
    face.faceLandmarks?.[0] ?? null,
    hands
  );
}

async function main() {
  resize();
  window.addEventListener("resize", resize);
  await initModels();
  await startCamera();
  tick();
}

main().catch(console.error);

window.addEventListener("beforeunload", () => {
  video.srcObject?.getTracks?.().forEach((t) => t.stop());
});