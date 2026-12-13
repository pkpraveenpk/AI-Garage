import json
import os
from datetime import datetime, timedelta

import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

load_dotenv()

def get_setting(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    return str(value or os.getenv(name, default)).strip()
GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

st.set_page_config(page_title="Weather Activity Planner", page_icon="🌦️", layout="centered")
st.title("🌦️ Weather Activity Planner")
st.write("Choose a place, activity, and time. The app checks the forecast and asks an LLM for practical advice.")

@st.cache_data(ttl=900, show_spinner=False)
def search_places(name: str):
    response = requests.get(GEO_URL, params={"name": name, "count": 8, "language": "en", "format": "json"}, timeout=(5, 15))
    response.raise_for_status()
    return response.json().get("results", [])

@st.cache_data(ttl=600, show_spinner=False)
def get_weather(latitude: float, longitude: float, timezone: str):
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,rain,showers,wind_speed_10m,wind_direction_10m,weather_code",
        "hourly": "temperature_2m,apparent_temperature,precipitation_probability,precipitation,wind_speed_10m,weather_code",
        "forecast_days": 2,
        "timezone": timezone,
    }
    response = requests.get(WEATHER_URL, params=params, timeout=(5, 20))
    response.raise_for_status()
    return response.json()

def ask_model(provider: str, prompt: str) -> str:
    if provider == "Gemini":
        key = get_setting("GOOGLE_API_KEY")
        if not key:
            raise ValueError("Add GOOGLE_API_KEY to this project's .env file.")
        model = ChatGoogleGenerativeAI(
            model=get_setting("GEMINI_MODEL", "gemini-3.8-flash"),
            google_api_key=key,
            temperature=0.3,
        )
    else:
        key = get_setting("GROQ_API_KEY")
        if not key:
            raise ValueError("Add GROQ_API_KEY to this project's .env file.")
        model = ChatGroq(
            model=get_setting("GROQ_MODEL", "allam-2-7b"),
            groq_api_key=key,
            temperature=0.4,
        )
    answer = model.invoke(prompt).text
    return answer if isinstance(answer, str) else str(answer)

with st.form("weather_form"):
    city = st.text_input("City", placeholder="e.g. Chennai")
    activity = st.selectbox("Activity", ["Walking", "Running", "Cycling", "Outdoor workout", "Picnic", "Custom"])
    custom_activity = st.text_input("Describe your activity (used when Activity is Custom)", placeholder="e.g. bird watching")
    hours_ahead = st.slider("When do you plan to go? (hours from now)", 0, 24, 0)
    provider = st.radio("LLM", ["Groq", "Gemini"], horizontal=True)
    submitted = st.form_submit_button("Get weather advice", type="primary")

if submitted:
    if not city.strip():
        st.error("Enter a city name.")
        st.stop()
    chosen_activity = custom_activity.strip() if activity == "Custom" else activity
    if not chosen_activity:
        st.error("Describe your activity.")
        st.stop()
    try:
        with st.spinner("Finding the location…"):
            places = search_places(city.strip())
        if not places:
            st.error("No matching place found. Try adding a state or country, such as ‘Springfield, Illinois’.")
            st.stop()
        place_labels = [", ".join(str(place.get(k)) for k in ("name", "admin1", "country") if place.get(k)) for place in places]
        chosen_label = st.selectbox("Choose the matching location", place_labels, index=0, key="place_choice")
        selected_place = places[place_labels.index(chosen_label)]
        timezone = selected_place.get("timezone", "auto")
        with st.spinner("Fetching the latest available forecast…"):
            weather = get_weather(selected_place["latitude"], selected_place["longitude"], timezone)
    except requests.Timeout:
        st.error("The weather service took too long to respond. Try again shortly.")
        st.stop()
    except requests.RequestException as exc:
        st.error(f"Weather service request failed ({type(exc).__name__}). Try again shortly.")
        st.stop()

    hourly = weather.get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        st.error("The forecast did not include hourly readings.")
        st.stop()
    current = weather.get("current", {})
    current_time_text = current.get("time")
    if current_time_text:
        current_local_time = datetime.fromisoformat(current_time_text)
    else:
        # Fallback only if the API omits current.time; align to the first forecast hour.
        current_local_time = datetime.fromisoformat(times[0])
        st.warning("The weather response did not include its current local time, so the first forecast hour is used as the reference.")

    desired_time = current_local_time + timedelta(hours=hours_ahead)
    # Hourly forecast values are timestamped on the hour; choose the first forecast hour at or after the requested time.
    target_hour = desired_time.replace(minute=0, second=0, microsecond=0)
    if desired_time > target_hour:
        target_hour += timedelta(hours=1)
    parsed_times = [datetime.fromisoformat(value) for value in times]
    future_indices = [i for i, value in enumerate(parsed_times) if value >= target_hour]
    nearest_index = future_indices[0] if future_indices else len(times) - 1
    selected_hour = {key: values[nearest_index] for key, values in hourly.items() if isinstance(values, list) and nearest_index < len(values)}
    location_name = ", ".join(str(selected_place.get(k)) for k in ("name", "admin1", "country") if selected_place.get(k))
    st.subheader(f"{location_name}")
    st.caption(f"You chose {hours_ahead} hour(s) from now · Forecast hour: {selected_hour.get('time', 'unknown')} · Local time zone: {weather.get('timezone', timezone)}")
    a, b, c = st.columns(3)
    a.metric("Temperature", f"{selected_hour.get('temperature_2m', '—')} °C")
    b.metric("Feels like", f"{selected_hour.get('apparent_temperature', '—')} °C")
    c.metric("Rain chance", f"{selected_hour.get('precipitation_probability', '—')}%")
    st.caption(f"Wind: {selected_hour.get('wind_speed_10m', '—')} km/h · Precipitation: {selected_hour.get('precipitation', '—')} mm")

    prompt = f"""You are a concise weather activity planner. Use the exact planned local time provided; do not convert it or reinterpret it. Begin by stating that exact local time. Based only on the forecast JSON below, advise whether the person should proceed, adjust the plan, or consider rescheduling their activity. Give 2-4 practical reasons tied to actual values, one preparation tip, and a brief uncertainty note. Do not invent conditions, claim certainty, or give medical advice. If the forecast data is missing, say so.
Activity: {chosen_activity}
Location: {location_name}
Planned local time (use this exact local time; do not convert it): {selected_hour.get('time')} ({weather.get('timezone', timezone)})
Hours from current local time: {hours_ahead}
Current conditions for context: {json.dumps(current, ensure_ascii=False)}
Hourly forecast for planned time: {json.dumps(selected_hour, ensure_ascii=False)}
"""
    try:
        with st.spinner(f"Getting advice from {provider}…"):
            advice = ask_model(provider, prompt)
        st.subheader("Your activity plan")
        st.markdown(advice)
    except Exception as exc:
        st.error(f"{provider} request failed ({type(exc).__name__}): {exc}")

st.divider()
st.caption("Weather values are model-based forecasts and can change. Check local official alerts for severe weather.")
