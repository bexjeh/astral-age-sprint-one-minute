import os
import shutil

out = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keyframes.jpg")
shutil.copyfile(src, out)
print(out)
print("bytes:", os.path.getsize(out))
