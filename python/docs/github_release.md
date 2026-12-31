# Publishing the repository

Suggested repository name: **BRACE-Finance**.

1. Extract the ZIP and open the top-level `BRACE-Finance` directory.
2. Review `LICENSE_NOTE.md` and `CITATION.cff`, choose a license, and optionally add the final manuscript or its public preprint link when available.
3. Create an empty repository under your own GitHub account (private initially if the paper is under review).
4. From the extracted repository root, run:

```bash
git init
git add .
git commit -m "Add reproducible BRACE-Finance manuscript implementation"
git branch -M main
git remote add origin https://github.com/YOUR-ACCOUNT/BRACE-Finance.git
git push -u origin main
```

Use Git rather than browser drag-and-drop for a multi-file repository. All individual release files are below GitHub's 100 MB hard limit. Some compressed reference archives are substantial; consider an archive deposit such as Zenodo for the full cumulative exploratory history and immutable published release, if desired. Do not publish automatically or include unpublished author-specific project files beyond the reviewed release. No GitHub repository, license, or DOI has been created by this packaging process.
