import os
import shutil
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))

OLD_FILE = os.path.join(BASE, "isl_samples.npz")
V2_FILE = os.path.join(BASE, "isl_samples_v2.npz")
BACKUP = os.path.join(BASE, "isl_samples_v2_before_merge.npz")

if not os.path.exists(OLD_FILE) or not os.path.exists(V2_FILE):
    raise SystemExit("Required dataset is missing.")

old = np.load(OLD_FILE, allow_pickle=True)
current = np.load(V2_FILE, allow_pickle=True)

old_X = old["X"].astype(np.float32)
old_y = old["y"]
new_X = current["X"].astype(np.float32)
new_y = current["y"]

if old_X.ndim != 2 or old_X.shape[1] != 63:
    raise SystemExit("Unexpected original dataset format.")

if new_X.ndim != 2 or new_X.shape[1] != 126:
    raise SystemExit("Unexpected V2 dataset format.")

if len(old_X) != len(old_y) or len(new_X) != len(new_y):
    raise SystemExit("Dataset labels and features do not match.")

# Back up current V2 before merging.
if not os.path.exists(BACKUP):
    shutil.copy2(V2_FILE, BACKUP)

zeros = np.zeros((len(old_X), 63), dtype=np.float32)

left = np.concatenate([old_X, zeros], axis=1)
right = np.concatenate([zeros, old_X], axis=1)

migrated_X = np.concatenate([left, right], axis=0)
migrated_y = np.concatenate([old_y, old_y], axis=0)

final_X = np.concatenate([new_X, migrated_X], axis=0)
final_y = np.concatenate([new_y, migrated_y], axis=0)

temp = V2_FILE + ".tmp.npz"

np.savez_compressed(temp, X=final_X, y=final_y)
os.replace(temp, V2_FILE)

print("\nMERGE SUCCESSFUL!")
print("Previous V2 samples:", len(new_X))
print("Migrated old samples:", len(migrated_X))
print("Total V2 samples:", len(final_X))
print("Feature shape:", final_X.shape)
print("\nSamples per letter:")

for letter in sorted(set(final_y)):
    print(letter, np.sum(final_y == letter))

print("\nBackup:", BACKUP)
print("Original dataset untouched.")
