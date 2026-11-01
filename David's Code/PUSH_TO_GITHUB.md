# Push these two policies to your GitHub branch

The ZIP is a curated source snapshot, not a Git repository. **Do not push directly to `main` without checking your team's workflow.**

1. Extract this ZIP, and copy its contents into the intended location of your local repository.
2. In PowerShell, from your Git repository root:

```powershell
git fetch origin
git switch YOUR_EXISTING_BRANCH
# Or: git switch -c YOUR_NEW_BRANCH
git status
git add .
git diff --cached --stat
git commit -m "Publish V20 match-win and V22 expected-leg House Ways"
git push -u origin HEAD
```

If the branch exists only on the remote, run `git switch --track origin/YOUR_EXISTING_BRANCH` instead. Check that staging does not include unrelated files. Confirm permission to publish the pretrained code/checkpoint first.
