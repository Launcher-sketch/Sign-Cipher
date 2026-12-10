import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OLD_FILE = os.path.join(BASE_DIR, "isl_samples.npz")
NEW_FILE = os.path.join(BASE_DIR, "isl_samples_v2.npz")

if not os.path.exists(OLD_FILE):
    raise SystemExit("Original alphabet dataset not found.")

if os.path.exists(NEW_FILE):
    raise SystemExit(
        "isl_samples_v2.npz already exists. "
        "It has been preserved. Rename or back it up before migrating again."
    )

data = np.load(OLD_FILE, allow_pickle=True)

X = data["X"]
y = data["y"]

if X.ndim != 2 or X.shape[1] != 63:
    raise SystemExit(
        f"Unexpected old feature shape: {X.shape}"
    )

if len(X) != len(y):
    raise SystemExit("Feature and label counts do not match.")

zeros = np.zeros((len(X), 63), dtype=np.float32)

# Old dataset does not record which hand was used.
# Create both possible one-hand placements.
left_samples = np.concatenate(
    [X.astype(np.float32), zeros], axis=1
)

right_samples = np.concatenate(
    [zeros, X.astype(np.float32)], axis=1
)

new_X = np.concatenate(
    [left_samples, right_samples], axis=0
)

new_y = np.concatenate([y, y], axis=0)

np.savez_compressed(
    NEW_FILE,
    X=new_X,
    y=new_y
)

print("\nMIGRATION SUCCESSFUL!")
print("Original samples:", len(X))
print("Migrated samples:", len(new_X))
print("Feature shape:", new_X.shape)
print("Labels preserved:", len(new_y))
print("Unique letters:", np.unique(new_y))
print("\nNew file:", NEW_FILE)
print("Original dataset remains untouched.")
