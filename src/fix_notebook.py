import json
import os

def fix_notebook():
    path = os.path.join("notebooks", "01_support_radar_mvp.ipynb")
    if not os.path.exists(path):
        print(f"Notebook not found at: {path}")
        return
        
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
        
    fixed = False
    for i, line in enumerate(lines):
        if "matched_topics" in line and "print(f" in line:
            # Replace the exact line with the correct JSON escaped string
            lines[i] = '    "    print(f\\"Eşleşen Konular: {result[\'matched_topics\']}\\" )\\n",\n'
            fixed = True
            print(f"Line {i} updated successfully.")
            break
            
    if fixed:
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(lines)
        print("Notebook saved successfully.")
    else:
        print("Target line not found in notebook.")

if __name__ == "__main__":
    fix_notebook()
