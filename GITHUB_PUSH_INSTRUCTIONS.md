# GitHub Push Instructions

The sanitized repository is ready at:

`/home/wt/pengyue/release/SceneHand`

It already has a local git commit:

`f699823 Initial open-source release`

## Create the GitHub Repository

1. Open GitHub in the browser account that is already logged in.
2. Create a new repository named `SceneHand`.
3. Keep it public if you want the paper link to resolve immediately.
4. Do not initialize with README, license, or `.gitignore`; this local release already contains them.

## Push

Replace `<your-github-username>` with the actual account or organization:

```bash
cd /home/wt/pengyue/release/SceneHand
git branch -M main
git remote add origin https://github.com/<your-github-username>/SceneHand.git
git push -u origin main
```

## Update Paper Link

After the repository exists, replace:

`https://github.com/your-username/SceneHand`

in these files:

- `/home/wt/pengyue/paper/accv2026_submission_bundle/main.tex`
- `/home/wt/pengyue/paper/manuscript/main.tex`
- `/home/wt/pengyue/paper/overleaf_bundle/main.tex`
- `/home/wt/pengyue/release/SceneHand/CITATION.cff`

Then recompile:

```bash
cd /home/wt/pengyue/paper/accv2026_submission_bundle
/home/wt/anaconda3/bin/tectonic -X compile main.tex --keep-logs --keep-intermediates
cp main.pdf ../scenehand_accv2026_compiled.pdf
```
