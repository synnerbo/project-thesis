# TIØ4550-Project-Thesis
Implementation of work in TIØ4550

## Get started
1. Clone repo

2. Create a folder named `data` so the path looks like this `tio4550-project-thesis/data/`
    - Insert `brent_input_eviews.csv` and `wti_input_eviews.csv` in the `data` folder

3. Create a folder named `notebooks_local` so the path looks like this `tio4550-project-thesis/notebooks_local/`
    - Code in this folder will be ignored when committing changes to Git.
    - Use it for experimenting and testing code.
    - Once the code works as intended, move or copy it into the `src/` folder structure.


## Branching workflow
`main` = integration branch \
`[your-name]/[task]` = short-lived branches for each student/task 

### Create a new feature branch (from develop)
git checkout main \
git pull \
git checkout -b [your-name]/[task]

### Work, commit, and push
git add . \
git commit -m "[short message]" \
git push -u origin "[your-name]/[task]"



