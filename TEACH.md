# TEACH.md — Comprehensive Educational & Operational Guide to WildEye

Monitoring local wildlife is important for biodiversity conservation, but continuous manual observation requires time and may disturb animals in their natural habitats. In traditional field biology, researchers spend hundreds of hours perched in observation hides or trekking through sensitive ecosystems, documenting animal behaviors, migratory paths, and breeding patterns. While direct human presence has yielded seminal ecological discoveries, it introduces unavoidable stressors: human scent can scare skittish herbivores away from essential watering holes, loud footfalls can flush ground-nesting birds, and frequent human traffic can alter the natural activity budgets of predator and prey species alike.

Furthermore, manual observation suffers from physical and temporal limitations. Human eyes grow fatigued after hours in the field, visibility drops sharply at dusk and dawn when many crepuscular and nocturnal species are most active, and remote or inhospitable terrains—such as steep mountain ridges, dense rainforest canopies, or freezing wetlands—present severe safety hazards for field biologists. In many regions facing rapid habitat fragmentation and biodiversity loss, there are simply not enough trained ecologists available to survey the vast territories requiring continuous stewardship.

Autonomous camera traps and computer-vision-driven monitoring systems solve this fundamental dilemma. By embedding intelligent sensors in fixed, non-invasive positions, ecologists can monitor critical ecological corridors around the clock without trampling vegetation, leaving scent trails, or altering animal routines. Automated systems capture high-resolution imagery and video only when motion occurs, preserving power and storage while accumulating longitudinal datasets that capture rare events, seasonal migrations, and subtle population shifts.

The WildEye project brings this cutting-edge ecological paradigm to life. By merging computer vision motion detection with state-of-the-art deep learning species classification, WildEye automates the labor-intensive pipeline of reviewing hours of empty camera footage. It automatically filters windblown vegetation, detects genuine animal movement, crops region-of-interest frames, identifies species across a taxonomy of 90 animal classes, and synthesizes field observations into accessible ecological telemetry. This document serves as the master guide for educators, students, parents, and field technologists seeking to deploy, understand, and learn from WildEye.

---

## Set Up

This section guides you step-by-step from cloning the repository to launching the full WildEye application on your local workstation or field laptop.

### 1. Prerequisites
Ensure you have the following installed on your host system:
- **Python 3.12** (verified compatible with TensorFlow 2.21, OpenCV, and modern scientific computing wheels).
- **Git** command line client.
- A functional webcam (for real-time live HUD monitoring) or sample video clips / images.

### 2. Clone the Repository
Open your preferred terminal (PowerShell or Command Prompt on Windows; Bash or Zsh on macOS/Linux) and clone the repository:

```bash
git clone https://github.com/your-username/WildEye.git
cd WildEye
```

*(If you downloaded the project as a `.zip` archive, extract it to your preferred folder and open a terminal inside that root `WildEye` directory.)*

### 3. Create and Activate a Virtual Environment
Isolating dependencies inside a virtual environment prevents version conflicts with other Python packages on your computer.

- **On Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
  *(If execution policies block the script, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.)*

- **On Windows (Command Prompt):**
  ```cmd
  python -m venv .venv
  .venv\Scripts\activate.bat
  ```

- **On macOS / Linux:**
  ```bash
  python3.12 -m venv .venv
  source .venv/bin/activate
  ```

### 4. Install Project Dependencies
Install all required libraries using the pinned versions specified in `requirements.txt`:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Alternatively, you can install the exact dependency set directly:
```bash
python -m pip install flask==3.1.3 tensorflow==2.21.0 opencv-python-headless==5.0.0.93 numpy==2.5.3 pandas==3.0.5 scikit-learn==1.9.1 scikit-image==0.26.0 matplotlib==3.11.2 markdown==3.11 pytest==9.1.1 kaggle==2.2.5
```

### 5. Verify Trained Model Files
WildEye comes configured to use pre-trained model weights stored in the `models/` directory:
- `models/species_classifier.keras` (or `models/efficientnetb0_best.keras` / `mobilenetv2_best.keras`)
- `models/species_classifier.tflite`
- `models/class_names.json`

If starting completely from scratch without pre-compiled weights, you can inspect or trigger the training pipeline with:
```bash
python -m src.wildeye.models.train
```

### 6. Run the Application
Start the WildEye Flask server by executing:

```bash
python app.py
```

Upon launching, terminal output will indicate that the trained classifier has loaded and the server is listening:
```text
 * Serving Flask app 'app'
 * Debug mode: off
 * Running on http://127.0.0.1:5000
Press CTRL+C to quit
```

Open your web browser and navigate to:
```
http://127.0.0.1:5000/
```

### 7. Run Unit Tests (Optional Verification)
To ensure all detection, taxonomy, and logging modules function correctly on your machine, execute:
```bash
pytest
```

---

## Visual ER Diagram for Running

The following Entity-Relationship (ER) diagram visualizes the active runtime entities, internal data models, physical input streams, and their relationships during execution of WildEye.

```mermaid
erDiagram
    OPERATOR ||--o{ VIDEO_SOURCE : controls
    OPERATOR ||--o{ DETECTION_LOG : reviews_and_exports
    
    VIDEO_SOURCE ||--|{ FRAME : streams
    VIDEO_SOURCE {
        string source_id PK "Device index, RTSP URL, or file path"
        string source_type "Webcam, Pre-recorded MP4, or Synthetic Stream"
        int frame_rate "Frames per second (FPS)"
        int resolution_w "Width in pixels"
        int resolution_h "Height in pixels"
    }

    FRAME ||--o{ MOTION_DETECTOR : evaluated_by
    FRAME {
        int frame_index PK "Sequential frame identifier"
        timestamp captured_at "UTC timestamp of capture"
        binary raw_matrix "BGR pixel array"
    }

    MOTION_DETECTOR ||--o{ DETECTED_CROP : triggers
    MOTION_DETECTOR {
        string algorithm "OpenCV MOG2 Background Subtractor"
        int history "Background learning buffer"
        float var_threshold "Variance threshold for pixel motion"
        boolean detect_shadows "Marks shadows as non-foreground"
        int min_contour_area "Noise filter threshold in square pixels"
    }

    DETECTED_CROP ||--|| SPECIES_CLASSIFIER : classified_by
    DETECTED_CROP {
        string crop_id PK "UUID of cropped target"
        int bbox_x "X coordinate of bounding box"
        int bbox_y "Y coordinate of bounding box"
        int bbox_w "Width of bounding box"
        int bbox_h "Height of bounding box"
        binary cropped_pixels "Extracted region of interest"
    }

    SPECIES_CLASSIFIER ||--|{ PREDICTION_RESULT : generates
    SPECIES_CLASSIFIER {
        string model_name "EfficientNet-B0 or MobileNetV2"
        string runtime_engine "TensorFlow Keras or TFLite"
        int input_size "Standardized target dimension (e.g. 224x224)"
        int total_classes "Total predictable species (90)"
        string quantization "Dynamic range quantized or float32"
    }

    PREDICTION_RESULT ||--|| TAXONOMY_REGISTRY : enriches_with
    PREDICTION_RESULT {
        string prediction_id PK "Unique prediction record"
        string predicted_label "Common species name (e.g. Red Panda)"
        float confidence_score "Softmax probability (0.0 to 1.0)"
        json top_5_distribution "Top 5 ranked species with probabilities"
    }

    TAXONOMY_REGISTRY {
        string common_name PK "Common English species name"
        string scientific_name "Binomial nomenclature"
        string kingdom "Taxonomic Kingdom (e.g. Animalia)"
        string phylum "Taxonomic Phylum (e.g. Chordata)"
        string class_name "Taxonomic Class (e.g. Mammalia)"
        string order_name "Taxonomic Order (e.g. Carnivora)"
        string family "Taxonomic Family (e.g. Ailuridae)"
        string conservation_status "IUCN Red List status (e.g. Endangered)"
    }

    PREDICTION_RESULT ||--o{ DETECTION_LOG : recorded_in
    DETECTION_LOG {
        string log_id PK "Sequential or UUID log entry"
        timestamp log_timestamp "Time logged to disk"
        string station_id FK "Sensor Station location identifier"
        string species_common FK "Taxonomic common name reference"
        float confidence "Classification confidence"
        string snapshot_path "Path to saved preview capture"
    }

    SENSOR_STATION ||--o{ DETECTION_LOG : collects_at
    SENSOR_STATION {
        string station_id PK "Station identifier (e.g. Station Alpha)"
        float latitude "GPS latitude coordinate"
        float longitude "GPS longitude coordinate"
        string habitat_type "Biome (Forest, Wetland, Meadow)"
        float battery_pct "Simulated telemetry battery"
        float temperature_c "Ambient temperature"
    }

    DETECTION_LOG ||--o{ DASHBOARD_TELEMETRY : visualised_in
    DASHBOARD_TELEMETRY {
        string view_name "Live HUD, Analytics Dashboard, Model Insights"
        json aggregated_metrics "Total counts, radar chart, order breakdown"
        string export_format "Downloadable CSV or JSON format"
    }
```

---

## Project Deep-Dive: For Students, Teachers, and Parents

WildEye bridges the gap between field biology and modern artificial intelligence. It transforms an abstract STEM concept into a tangible, observable system that can be studied and enjoyed by learners of all ages.

### 1. For Students: The Young Biologist & Aspiring AI Engineer
- **What is WildEye doing under the hood?**
  Think of WildEye as a diligent ecological scout that never sleeps. When a camera is aimed at a garden, a forest trail, or an outdoor feeder, the computer vision subsystem watches every frame. If nothing moves, WildEye rests its processor, saving energy. But the moment an animal darts across the frame, WildEye draws a bounding box around it, cuts out that specific rectangular photo, and hands it over to an artificial neural network.
- **The Neural Network as a Digital Brain:**
  The neural network doesn't "know" what an animal is the way humans do. Instead, it has studied thousands of photos during its training phase. The earliest layers of the network look for simple shapes—whiskers, feather outlines, paw edges, and tail curves. Deeper layers combine these shapes into ears, snout shapes, fur patterns, and coloration. Finally, it outputs a ranked list of probabilities (e.g., *94% Red Fox, 4% Coyote, 2% Domestic Dog*).
- **Cool Projects Students Can Try:**
  - **Backyard Wildlife Census:** Point a webcam out your window at a bird feeder or garden corner for 24 hours. Export the CSV detection log from WildEye and analyze peak activity hours.
  - **Science Fair Investigation:** Compare how classification accuracy changes under different lighting conditions (full sun vs. overcast vs. dusk) or test if animals with camouflage (like hares or deer) take longer for the motion detector to isolate.
  - **Explainability Sleuthing:** Visit the `/model-insights` page to inspect Grad-CAM heatmaps. See which visual features the AI actually focused on to make its decision—did it look at the beak, the wings, or the eyes?

### 2. For Teachers: Integrating WildEye into the Classroom
- **Cross-Disciplinary Learning (Biology + Computer Science):**
  WildEye is a turnkey vehicle for cross-disciplinary curricula:
  - **Taxonomy & Evolution:** When an animal is detected, WildEye displays its full Linnaean classification (Kingdom, Phylum, Class, Order, Family, Genus, Species) and IUCN Red List conservation status. Teachers can challenge students to observe phylogenetic clustering (e.g., why does the model sometimes confuse two species in the same family, such as dogs and wolves, but never a mammal and a reptile?).
  - **Data Science & Analytics:** The WildEye dashboard provides radar charts of taxonomic orders, daily detection timelines, and geographic station heatmaps. Students can import the exported CSV logs into Google Sheets, Excel, or Python Pandas to calculate Shannon-Wiener biodiversity indices, species richness, and relative abundance.
  - **Algorithmic Ethics & Real-World AI Limits:** Teach students that AI models are only as good as their training data. Discuss why a model trained on bright, posed nature photographs might stumble when shown grainy night-vision camera trap photos (the "domain gap" problem).
- **Classroom Discussion Prompts:**
  1. *How does automated wildlife tracking change our ability to respond to climate change and habitat destruction?*
  2. *What are the tradeoffs between running a massive, highly accurate AI model in the cloud versus a compressed, energy-efficient model on a battery-powered device in a remote jungle?*

### 3. For Parents: Engaging Family Science & Outdoor Exploration
- **Bridging Screen Time and the Real World:**
  Instead of passive digital consumption, WildEye turns technology into a lens for discovering the natural world just outside your home. Families can set up an old laptop or webcam overlooking the backyard, porch, or bird bath, transforming a rainy weekend into a wildlife safari.
- **Sparking Wonder & Conservation Awareness:**
  Children love checking the dashboard in the morning to discover what visited during dawn or overnight—whether a neighborhood raccoon, an adventurous squirrel, or a migratory songbird. This immediate feedback connects young learners to local biodiversity and fosters empathy for living creatures sharing our urban and suburban habitats.
- **Safe, Private, and Local:**
  WildEye runs 100% locally on your computer. No camera feeds or images are sent to external cloud servers, ensuring full household privacy.

---

## Techniques & Models

WildEye employs a layered pipeline combining traditional computer vision, deep convolutional neural networks, transfer learning, post-training edge quantization, and explainable AI.

```
+-----------------------------------------------------------------------------------------+
|                                    WILDEYE PIPELINE                                     |
+-----------------------------------------------------------------------------------------+
|                                                                                         |
|  [ Live Camera / Video Stream ]                                                         |
|                 |                                                                       |
|                 v                                                                       |
|  [ MOG2 Motion Subtractor ]  --> No motion detected? --> Discard frame (save compute)   |
|                 |                                                                       |
|                 v Motion detected!                                                      |
|  [ Contour Extraction & Bounding Box Cropping ]                                         |
|                 |                                                                       |
|                 v                                                                       |
|  [ Image Preprocessing & Resizing (224x224) ]                                           |
|                 |                                                                       |
|                 v                                                                       |
|  [ EfficientNet-B0 / MobileNetV2 Backbone ] (ImageNet Pre-trained + Fine-Tuned)          |
|                 |                                                                       |
|                 v                                                                       |
|  [ Softmax Classification (90 Species Classes) ]                                        |
|                 |                                                                       |
|                 +-----------------------------------+-----------------------------------+
|                 |                                   |                                   |
|                 v                                   v                                   v
|      [ Taxonomic Enrichment ]             [ Grad-CAM XAI ]              [ TFLite Edge ] 
|      (Order, Family, IUCN)           (Gradient feature heatmaps)    (Quantized for field SBCs)
+-----------------------------------------------------------------------------------------+
```

### 1. Motion Detection: OpenCV MOG2 Background Subtraction
- Rather than running heavy neural network inferences on every single video frame (which consumes excessive CPU/GPU power and drains field batteries), WildEye implements a **Gaussian Mixture-based Background/Foreground Segmentation Algorithm (MOG2)** via OpenCV (`cv2.createBackgroundSubtractorMOG2`).
- **How it works:** MOG2 models the background history of each pixel over time using a mixture of Gaussians. It isolates foreground motion while automatically detecting and dampening shadows (`detectShadows=True`).
- **Contour Filtering:** Morphological opening/closing removes sensor noise, and a minimum contour area threshold filters out micro-movements like swaying grass leaves, isolating the genuine animal bounding box.

### 2. Deep Convolutional Neural Networks (CNNs)
WildEye compares and evaluates two leading edge-friendly CNN architectures:
- **MobileNetV2:** Utilizes depthwise separable convolutions and inverted residual blocks with linear bottlenecks, providing ultra-fast inference (~63.9 ms on CPU) with a low parameter count (~2.37M).
- **EfficientNet-B0 (The Shipped Architecture):** Employs compound scaling, balancing depth, width, and image resolution using Neural Architecture Search (NAS) and mobile inverted bottleneck convolutions (MBConv) with Squeeze-and-Excitation blocks.
- **Why EfficientNet-B0 Won:** EfficientNet-B0 achieved a superior **92.7% test accuracy** and **97.4% Macro PR-AUC** across the 90 species classes, offering the optimal balance between high diagnostic accuracy and real-time execution capability (~75.7 ms latency on CPU).

### 3. Transfer Learning & Training Protocol
- **ImageNet Initialization:** Both base networks were initialized with weights pre-trained on ImageNet-1k, giving the models foundational feature detectors for edges, textures, and biological forms.
- **Two-Stage Fine-Tuning:**
  1. *Stage 1 (Feature Extraction):* The backbone base layers were frozen, and only the custom dense classification head (GlobalAveragePooling2D, Dropout 0.3, Dense with Softmax) was trained with an Adam optimizer (`lr=1e-3`).
  2. *Stage 2 (Fine-Tuning):* The base network was unfrozen from layer 100 onward and fine-tuned at a lower learning rate (`lr=1e-4` or `1e-5`) with cosine decay, allowing the model to adapt high-level visual representations specifically to subtle animal anatomical distinctions.
- **Class Imbalance Mitigation:** To handle unequal representation across the 90 species without oversampling identical images, WildEye computes balanced class weights via `scikit-learn` and applies them directly inside `model.fit(..., class_weight=...)`.

### 4. Edge Deployment & TFLite Quantization
To allow deployment on low-power single-board computers (such as Raspberry Pi 4/5 or NVIDIA Jetson Nano), WildEye benchmarks and converts models using TensorFlow Lite (`tf.lite`):
- **Dynamic Range Quantization:** Quantizes weights from 32-bit floating point down to 8-bit integers post-training while performing activations in float during runtime.
- **Performance:** This reduced model footprint from **46.98 MB down to just 4.47 MB** (a ~90% compression) while retaining **92.6% accuracy** (a negligible 0.1% delta from full precision) and dramatically reducing memory bandwidth requirements.

### 5. Explainable AI (XAI) via Grad-CAM
- To prevent "black box" blind trust, WildEye incorporates **Gradient-weighted Class Activation Mapping (Grad-CAM)** implemented directly with `tf.GradientTape`.
- Grad-CAM computes the gradients of the top predicted class score with respect to the feature map activations of the final convolutional layer.
- By projecting the weighted feature activations back as a heat map over the input image, researchers can visually verify whether the neural network made its classification based on animal features (horns, beak, fur pattern) rather than extraneous background artifacts (fence wires, water ripples, sky color).

---

## Do's and Don'ts

To ensure safe, ethical, and reliable operation of WildEye in both educational and field settings, adhere to the following principles:

### 1. Field Biology & Ethical Wildlife Monitoring
- [x] **DO** position cameras and sensors at non-intrusive distances, utilizing optical zoom or wide-angle lenses to avoid encroaching on nesting sites, dens, or feeding grounds.
- [x] **DO** check local wildlife protection regulations, park rules, and obtain necessary permits before mounting monitoring hardware in nature reserves, public parks, or conservation areas.
- [x] **DO** use passive infrared (PIR) triggers or ambient light cameras during daylight, and no-glow infrared (940nm) illuminators at night to avoid flashing or blinding nocturnal wildlife.
- [x] **DO** secure all cables, mounts, and battery enclosures to ensure animals cannot chew on wires or become entangled in equipment.
- [ ] **DON'T** bait, lure, or feed animals to bring them closer to your camera lens. Artificial feeding disrupts natural foraging behaviors, spreads disease, and habituates wildlife to human presence.
- [ ] **DON'T** disclose precise GPS coordinates of rare, endangered, or high-value poached species in public forums, social media, or open logs. Mask or generalize sensor station locations when sharing data.
- [ ] **DON'T** leave litter, plastic zip ties, discarded tape, or leaking batteries in natural habitats. Follow strict "Leave No Trace" ethics.

### 2. Machine Learning, Data Handling & Interpretation
- [x] **DO** treat model predictions as statistical probabilities rather than definitive ground truth. Always verify rare or critical sightings through manual human inspection.
- [x] **DO** inspect Grad-CAM heatmaps on the `/model-insights` page when uncertain why a specific species was classified, verifying that the model's focus corresponds to genuine anatomical features.
- [x] **DO** periodically export detection logs via `/api/export_detections` and archive raw captures to build longitudinal biodiversity records.
- [x] **DO** acknowledge the "domain gap": remember that the model was trained on curated animal photographs and may experience lower confidence when processing low-resolution, rain-streaked, or motion-blurred field video.
- [ ] **DON'T** make irreversible conservation interventions, population cullings, or legal designations based solely on automated classifier outputs without expert human verification.
- [ ] **DON'T** alter or truncate classes in `class_names.json` without retraining the corresponding classification head—doing so causes misaligned index-to-label lookups.
- [ ] **DON'T** ignore low-confidence alerts. Filter out classifications below the designated confidence threshold (e.g. < 60%) to prevent false-positive contamination of your biodiversity datasets.

### 3. Software Environment & System Operation
- [x] **DO** run the project inside its designated virtual environment (`.venv`) with the specified Python 3.12 packages to prevent library collisions.
- [x] **DO** test your webcam and video inputs locally before leaving for outdoor field deployment.
- [x] **DO** execute unit tests with `pytest` after any code modification to verify that background subtraction, taxonomy lookup, and logging functions remain intact.
- [x] **DO** use the TFLite quantized model (`species_classifier.tflite`) if deploying on battery-constrained or low-RAM edge devices like Raspberry Pi.
- [ ] **DON'T** reload the Keras or TFLite model inside web request handlers or per-frame loops. The model is intentionally loaded once at startup in `app.py` to preserve performance.
- [ ] **DON'T** share a single `cv2.BackgroundSubtractorMOG2` instance across different video sources or different video files—each video stream requires its own background subtractor to learn its specific background.
- [ ] **DON'T** commit massive video files, heavy raw image datasets, or `.venv` binaries to version control. Always maintain the cleanliness defined in `.gitignore`.

---

## Live Motion Monitor (Continuous Webcam Detection)

The `/live-monitor` page extends WildEye's detection pipeline to run continuous OpenCV `MOG2` background subtraction against a live browser webcam feed without requiring WebRTC or server-side camera access.

- **Polling & Stateful Sessions (`src/wildeye/detection/live_session.py`, `/api/motion_frame`)**:
  - The browser captures frames on a configurable `setInterval` (`CONFIG.detection.live_capture_interval_ms`, default `800ms`) and sends them with a page-load `session_id` UUID.
  - Because `cv2.createBackgroundSubtractorMOG2()` is stateful frame-over-frame, the backend maintains an in-memory `_LIVE_SESSIONS` dictionary (single-user local prototype) and evicts idle sessions after `CONFIG.detection.live_session_ttl_seconds` (default `120s`).
  - Detections clearing the threshold are logged with `source="live_monitor"` using the existing CSV schema.
- **Dog Alert (`CONFIG.detection.alert_species`)**:
  - When a detected species matches `alert_species` (default `["dog"]`, case-insensitive) and clears the confidence threshold, `/api/motion_frame` returns `"is_alert": true`.
  - The frontend unlocks a synthesized `AudioContext` tone on the user's first interaction (to satisfy browser autoplay rules), plays the alarm, and triggers a full-viewport crimson edge flash (`#alertFlashOverlay`), debounced until the alert clears or a 5-second cooldown passes.
- **Confidence Threshold Slider**:
  - The `/live-monitor` slider (`0–100%`, defaulting to `CONFIG.detection.confidence_threshold * 100`) sends a per-request `"confidence_threshold"` float (`0.0–1.0`) to `/api/motion_frame`, overriding logging and alert decisions for that request without mutating global `CONFIG`.
