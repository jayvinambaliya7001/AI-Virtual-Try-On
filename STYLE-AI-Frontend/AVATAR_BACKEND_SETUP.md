# STYLE AI — Personal 3D Avatar Backend Setup Guide

## Architecture
- **Frontend**: React + Vite + Three.js (`GLTFLoader` + `OrbitControls`).
- **Backend**: Express + Multer + Sharp (`server/index.js`) exposing:
  - `GET /api/avatar/health`
  - `POST /api/avatar/generate`
  - `POST /api/avatar/:id/customize`
  - `DELETE /api/avatar/:id/photos`
  - `DELETE /api/avatar/:id`

## Running Locally
1. Start the avatar backend server:
   ```powershell
   npm.cmd run server
   ```
2. Start the Vite frontend dev server (proxies `/api/*` to `http://127.0.0.1:4000`):
   ```powershell
   npm.cmd run dev
   ```

## Generation Modes
### 1. Local Silhouette-Calibrated GLB Pipeline (Default when no external key is set)
- Uses `sharp` on the server to analyze foreground body silhouette ratios across the uploaded **Front** and **Side** full-body photographs and sample skin tone from the optional **Face** (or front) photo.
- Compiles a binary glTF 2.0 `.glb` mesh parameterized with the customer's extracted proportions (`shoulderWidthCm`, `chestCm`, `waistCm`, `hipsCm`, `heightCm`, `inseamCm`) and renders it inside Three.js.
- The UI clearly states when running in this local parametric mode so there are no false claims of external photorealistic neural reconstruction.

### 2. External AI Photorealistic 3D Provider (Optional via `.env`)
To connect an external AI 3D avatar reconstruction provider (such as Avaturn, Meshy, Tripo3D, or a private SMPL-X microservice), create a `.env` file in the project root (see `.env.example`):

```env
PORT=4000
AVATAR_PROVIDER=external
AVATAR_API_URL=https://your-avatar-provider.example.com/v1/avatars/generate
AVATAR_API_KEY=your_private_server_side_api_key
```

Private API keys are read exclusively by the Node backend (`server/services/externalProvider.js`) and are never exposed in frontend code.
