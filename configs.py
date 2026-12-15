runtime_packages = [
    "torch",
    "torchaudio",
    "datasets",
    "transformers",
    "peft",
    "huggingface_hub",
    "bitsandbytes",
    "accelerate",
    "soundfile",
    "librosa",
    "scipy",
]

# Hardware configrations
PRESET = {
    "smoke": {
         "gpu": None, 
         "cpu": 8.0, 
         "memory": 16384, 
         "timeout": 600
        },
    "t4": {
         "gpu": "T4", 
         "cpu": 4.0, 
         "memory": 16384, 
         "timeout": 1800
        },
    "a10g": {
         "gpu": 
         "A10G", 
         "cpu": 4.0, 
         "memory": 116384, 
         "timeout": 3600
        },
    "a100": {
         "gpu": "A100-40GB", 
         "cpu": 8.0, 
         "memory": 32768, 
         "timeout": 3600
        },

    "a10g_x2": {
            "gpu": "A10G:2",
            "cpu": 8.0,
            "memory": 32768,
            "timeout": 3600,
        },
        "l4_x2": {
            "gpu": "L4:2",
            "cpu": 8.0,
            "memory": 32768,
            "timeout": 3600,
        },
        "a100_x2": {
            "gpu": "A100-40GB:2",
            "cpu": 16.0,
            "memory": 65536,
            "timeout": 3600,
        },
        "h100_x2": {
            "gpu": "H100:2",
            "cpu": 16.0,
            "memory": 65536,
            "timeout": 3600,
        },
        "b200": {
        "gpu": "B200",
        "cpu": 8.0,
        "memory": 32768,
        "timeout": 300,
    },
    "b200_x2": {
        "gpu": "B200:2",
        "cpu": 16.0,
        "memory": 65536,
        "timeout": 300,
    },
}