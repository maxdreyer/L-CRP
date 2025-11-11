#!/usr/bin/env python3
"""Helper script to list COCO class IDs and names."""

from datasets.coco2017 import class_names

print("COCO 2017 Class IDs and Names:")
print("=" * 50)
for i, name in enumerate(class_names):
    print(f"Class {i:2d}: {name}")

print("\n" + "=" * 50)
print(f"Total: {len(class_names)} classes")

