# Weather Activity Planner

A Streamlit app that looks up a city, fetches the Open-Meteo weather forecast for the selected time, and asks Gemini or Groq for activity-specific advice. Open-Meteo's geocoding and forecast APIs do not need an API key for non-commercial use. The LLM provider needs its own key.

## Set up the environment

`uv` is already installed globally. From this directory, create a separate virtual environment and install this project's dependencies:

```cmd
cd /d "K:\Dev\projects\Agentic AI\Weather App"
uv sync
```

Copy `.env.example` to `.env`, then add whichever model API key you want to use. Defaults are `gemini-3.8-flash` and `allam-2-7b`; you can change the model names in `.env` if your provider account uses different IDs.

## Run

```cmd
uv run streamlit run app.py
```

The app accepts a city, activity, and planned time. If geocoding returns multiple matches, choose the right one. It displays the selected hour's forecast beside the LLM advice. Forecasts are model-based estimates, not guaranteed observations.
