# Talent Signal Console

Talent Signal Console is a Streamlit applicant-tracking dashboard for turning a job description and candidate evidence into a ranked, reviewable shortlist.

## What it does

- `Home.py` opens the workflow and shared navigation
- `pages/1_Role_Profile.py` builds the target role profile from the job description
- `pages/2_Candidate_Intake.py` handles resume upload and extraction
- `pages/3_Rank_Board.py` ranks and filters candidates
- `pages/4_Candidate_Evidence.py` shows the evidence behind each score
- `pages/5_Signal_Analytics.py` summarizes score patterns and coverage
- `pages/6_Export_Package.py` prepares a shareable export bundle

## Run locally

```bash
pip install -r requirements.txt
streamlit run Home.py --server.headless=true --server.port=8501
```

## Project notes

- The reusable scoring and extraction logic lives under `app/`
- Sample CSV inputs live in `app/csv_files/`
- Runtime reports are written to `app/outputs/` and `app/json_files/`
- Generated artifacts and local caches are ignored so the Git history stays clean
