# AI Virtual Try-On

Preview a garment on your own photo, adjust the studio lighting, and download the result as a PNG. The app uses your pose and the garment image to generate a new outfit preview.

[Local setup](#local-setup) · [Model files](#model-files) · [Troubleshooting](#troubleshooting) · [License](#license)

## Try an outfit

1. Upload a clear, front-facing photo. Keep the clothing area visible and your arms slightly away from your body.
2. Choose a garment category and upload a product photo showing the full garment.
3. Start the try-on and follow the progress on screen.
4. Check the neckline, sleeves, pattern, and edges. Adjust the lighting and download the PNG.

For example, you can preview a blue wrap top over a pink shirt and see where the neckline and side tie appear. Use the seller’s size chart to check measurements. Generated images can change fabric details and cannot predict physical fit.

## How it works

| Stage | What happens |
| --- | --- |
| Upload | The web interface collects the two images and garment category. The server tracks the request and reports progress. |
| Photo analysis | Pose estimation and human parsing locate body landmarks and identify the clothing region. |
| Try-on | Leffa generates the garment on the person using the pose and clothing region. |
| Finishing | OpenCV helps refine the image. Studio lighting controls let you adjust the final preview. |

## Local setup

Use Git, Python, and Node.js with npm. Check the component guides for supported versions and hardware requirements before installing the AI dependencies.

### 1. Clone the repository

Run these commands in PowerShell.

```powershell
git clone https://github.com/jayvinambaliya7001/AI-Virtual-Try-On.git
cd AI-Virtual-Try-On
git ls-files | Select-String 'README|requirements.*txt|pyproject.toml|package.json|\.env\.example|SETUP|INSTALL'
```

The clone contains another directory named `AI-Virtual-Try-On`. Start each section below from the **outer** directory, where this README lives.

| Path | Contents |
| --- | --- |
| [STYLE-AI-Frontend](./STYLE-AI-Frontend/) | Web interface |
| [AI-Virtual-Try-On](./AI-Virtual-Try-On/) | Backend project |
| [backend-python](./AI-Virtual-Try-On/backend-python/) | Python image processing and inference |
| [app/models](./AI-Virtual-Try-On/backend-python/app/models/) | Python adapters for pose estimation, parsing, try-on, and lighting |

### 2. Prepare the Python environment

```powershell
cd .\AI-Virtual-Try-On\backend-python
py -m venv .venv
if (Test-Path .\requirements.txt) {
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
}
```

If the dependency file is elsewhere, use the path from step 1. Follow the backend guide for any additional repositories and model downloads. Use the Python interpreter inside `.venv` when starting the inference service.

### 3. Configure and start the services

Check each component for an environment template. If provided, copy it to a local `.env` file and fill in the required values. Keep credentials and personal photos out of Git.

Start the Python inference service first, followed by the application server. Use the launch commands in the component guides. For a server with a `package.json`, run `npm run` in its directory to list available scripts. Make sure the server points to the inference service and the frontend points to the server.

### 4. Start the frontend

Open a second PowerShell terminal at the repository root. If the frontend uses npm, run the following from the directory containing its `package.json`.

```powershell
cd .\STYLE-AI-Frontend
if (Test-Path .\package-lock.json) { npm ci } else { npm install }
npm run
```

If the script list includes `dev`, run `npm run dev`. If it lists `start` instead, run `npm start`. Open the local URL printed by the terminal.

### 5. Check the complete workflow

Use two sample images you have permission to use. Submit a try-on, confirm that progress updates appear, and open the downloaded PNG. If generation stops, check the first error in the server and Python terminals.

## Model files

The Python files in `app/models/` load and run the models. Trained weights are separate downloads. A successful Git clone alone does not confirm that the weights are available.

| Component | Weight filenames referenced by the code |
| --- | --- |
| DensePose | `model_final_162be9.pkl` |
| DWPose | `yolox_l.onnx`, `dw-ll_ucoco_384.onnx` |
| Leffa | `virtual_tryon.pth` or `virtual_tryon_dc.pth`, depending on the configuration |
| SCHP | `exp-schp-201908261155-lip.pth` |
| YOLO | `yolov8n.pt` |

Check the selected adapter for its expected path and download behavior. Use the model publisher’s instructions and review the license for each weight file.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| Python cannot import `app.models` | Run `git ls-files -- AI-Virtual-Try-On/backend-python/app/models` from the outer root. Confirm that the Python files are listed and that the service starts from the correct directory. |
| Git skips new Python adapters | Run `git check-ignore -v AI-Virtual-Try-On/backend-python/app/models/example.py`. A broad `models/` rule can hide nested source files. Use `/models/` to target only the models directory beside that ignore file. |
| A weight file is missing | Compare the path in the error with the adapter configuration. Check for incomplete downloads and available disk space. |
| npm cannot find `package.json` | Use the file list from step 1 to locate the correct package directory. |
| The page loads but generation fails | Check both service URLs, confirm that both backend processes are running, and inspect the inference log. |

## License

The repository includes an [MIT License](./LICENSE). Third-party models, datasets, and dependencies may have separate terms.

Maintained by [Jayvin Ambaliya](https://github.com/jayvinambaliya7001).

