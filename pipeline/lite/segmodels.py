"""Alternative semantic heads for pipeline/lite/perceive.py (--seg-model), all returning Cityscapes train ids 0-18.

  segformer   nvidia/segformer-b2-finetuned-cityscapes-1024-1024  (default, in perceive.py itself)
  eomt        tue-mps/cityscapes_semantic_eomt_large_1024  card MIT, DINOv2 backbone, Cityscapes data (non-commercial).
              ~25x slower than SegFormer-B2 on MPS and not better on our boxes: see research/10. Needs transformers >= 5.
  m2f_vistas  facebook/mask2former-swin-large-mapillary-vistas-semantic  65 Vistas classes mapped onto the 19
              Cityscapes ids, plus a lane-paint mask. EVAL ONLY: card says "license: other" and the Mapillary Vistas
              terms are unresolved (research/07 1.3), so never use it for anything shipped.

Each loader returns (fn(rgb_small_uint8) -> (labels uint8 at the input size, paint bool or None), repo, licence note).
"""
import numpy as np

# Vistas class name -> Cityscapes train id (255 = fall back to 3 building, a harmless static class)
VISTAS_TO_CITY = {
    "Road": 0, "Service Lane": 0, "Bike Lane": 0, "Parking": 0, "Crosswalk - Plain": 0, "Lane Marking - Crosswalk": 0,
    "Lane Marking - General": 0, "Manhole": 0, "Pothole": 0, "Catch Basin": 0, "Rail Track": 0,
    "Sidewalk": 1, "Curb": 1, "Curb Cut": 1, "Pedestrian Area": 1,
    "Building": 2, "Bridge": 2, "Tunnel": 2, "Wall": 3, "Fence": 4, "Guard Rail": 4, "Barrier": 4,
    "Pole": 5, "Utility Pole": 5, "Street Light": 5, "Traffic Sign Frame": 5, "CCTV Camera": 5, "Junction Box": 5,
    "Traffic Light": 6, "Traffic Sign (Front)": 7, "Traffic Sign (Back)": 7, "Billboard": 7, "Banner": 7,
    "Vegetation": 8, "Terrain": 9, "Sand": 9, "Snow": 9, "Mountain": 9, "Water": 9, "Sky": 10,
    "Person": 11, "Bicyclist": 12, "Motorcyclist": 12, "Other Rider": 12,
    "Car": 13, "Truck": 14, "Caravan": 14, "Trailer": 14, "Other Vehicle": 14, "Bus": 15, "On Rails": 16,
    "Motorcycle": 17, "Bicycle": 18, "Wheeled Slow": 18, "Ground Animal": 255, "Bird": 255, "Boat": 255,
    "Ego Vehicle": 255, "Car Mount": 255,
}
VISTAS_PAINT = ("Lane Marking - General", "Lane Marking - Crosswalk", "Crosswalk - Plain")


def load(name, dev):
    import torch
    if name == "eomt":
        from transformers import AutoImageProcessor, EomtForUniversalSegmentation
        repo = "tue-mps/cityscapes_semantic_eomt_large_1024"
        proc, model = AutoImageProcessor.from_pretrained(repo), EomtForUniversalSegmentation.from_pretrained(repo).to(dev).eval()

        def fn(rgb):
            h, w = rgb.shape[:2]
            inp = proc(images=rgb, return_tensors="pt")
            inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
            with torch.inference_mode():
                lab = proc.post_process_semantic_segmentation(model(**inp), target_sizes=[(h, w)])[0]
            return lab.byte().cpu().numpy(), None
        return fn, repo, "MIT card; Cityscapes training data (non-commercial); DINOv2 backbone Apache-2.0"
    if name == "m2f_vistas":
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        repo = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
        proc = AutoImageProcessor.from_pretrained(repo)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(repo).to(dev).eval()
        lut = np.full(256, 3, np.uint8)
        paint = np.zeros(256, bool)
        for k, v in model.config.id2label.items():
            c = VISTAS_TO_CITY.get(v, 3)
            lut[int(k)] = 3 if c == 255 else c
            paint[int(k)] = v in VISTAS_PAINT

        def fn(rgb):
            h, w = rgb.shape[:2]
            inp = proc(images=rgb, return_tensors="pt")
            inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
            with torch.inference_mode():
                lab = proc.post_process_semantic_segmentation(model(**inp), target_sizes=[(h, w)])[0].byte().cpu().numpy()
            return lut[lab], paint[lab]
        return fn, repo, "EVAL ONLY: card 'license: other'; Mapillary Vistas terms unresolved"
    raise ValueError(f"unknown --seg-model {name!r}")
