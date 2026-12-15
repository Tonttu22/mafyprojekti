from scipy.signal import butter, filtfilt, welch
import streamlit as st
from streamlit_folium import st_folium
import folium
import numpy as np
import pandas as pd

url = "https://raw.githubusercontent.com/Tonttu22/mafyprojekti/main/matfysprojekti/data/Linear%20Acceleration.csv"
url2 = "https://raw.githubusercontent.com/Tonttu22/mafyprojekti/main/matfysprojekti/data/Location.csv"

df = pd.read_csv(url)
df2 = pd.read_csv(url2)

df['Aika (s)'] = df['Time (s)'] - df['Time (s)'].min()

def butter_lowpass_filter(data, cutoff, fs, nyq, order):
    normal_cutoff = cutoff / nyq
    # Get the filter coefficients
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y


#filtterien parametrit
T = np.max(df['Time (s)']) - np.min(df['Time (s)'])
n = len(df['Time (s)'])
f_s = n/T
nyq = f_s/2
order = 3
cutoff = 1/0.4

df['acc_filt'] = butter_lowpass_filter(
    df['Linear Acceleration y (m/s^2)'],
    cutoff, f_s, nyq, order
)

#askelmäärän laskeminen
df['acc_diff'] = df['acc_filt'].diff()

nollat_ylitykset = 0
huiput = 0

for i in range(n-1):
    if df['acc_diff'].iloc[i]/df['acc_diff'].iloc[i+1] < 0:
        huiput = huiput + 1
    if df['acc_filt'].iloc[i]/df['acc_filt'].iloc[i+1] < 0:
        nollat_ylitykset = nollat_ylitykset + 1

askeleet_nollaylityksista = int(nollat_ylitykset/2)
askeleet_huipuista = int(huiput/2)


aikavali = st.slider(
    "Näytettävä aikaväli (s)",
    min_value=0,
    max_value=int(df["Aika (s)"].max()),
    value=(0, int(df["Aika (s)"].max()))
)

naytettava_data = df[
    (df["Aika (s)"] >= aikavali[0])
    & (df["Aika (s)"] <= aikavali[1])
]

#kuvaaja
st.subheader(
    "Suodatetun kiihtyvyysdatan y-komponentti"
)

chart_data = pd.DataFrame({
    "Aika [s]": naytettava_data["Aika (s)"],
    "Alkuperäinen a_y (m/s^2)": naytettava_data["Linear Acceleration y (m/s^2)"],
    "Suodatettu a_y (m/s^2)": naytettava_data["acc_filt"]
})

st.line_chart(
    chart_data,
    x='Aika [s]',
    y=['Alkuperäinen a_y (m/s^2)', 'Suodatettu a_y (m/s^2)'],
    x_label='Aika [s]',
    y_label='Suodatettu a_y (m/s^2)',
    height=300
)

#askelmäärät
st.write('Askelmäärä nollan ylityksistä laskettuna on:', askeleet_nollaylityksista)
st.write('Askelmäärä huippujen määrästä laskettuna on:', askeleet_huipuista)


#askelmäärä fourier analyysillä

#näytteenottotaajuus aikaleimoista
acc_time = df['Time (s)'].to_numpy()
time_step = np.median(np.diff(acc_time))
fs_fourier = 1 / time_step

window_duration = 5
window_size = int(round(window_duration * fs_fourier))

total_steps_fourier = 0

for i in range(0, len(df['acc_filt']), window_size):
    segment = df['acc_filt'].iloc[i:i + window_size].to_numpy()

    if len(segment) < 3 * fs_fourier:
        continue

    hann = np.hanning(len(segment))
    fft_values = np.fft.rfft(segment * hann)
    frequencies = np.fft.rfftfreq(len(segment), d=1 / fs_fourier)
    amplitudes = np.abs(fft_values)

    walking = (frequencies >= 0.7) & (frequencies <= 4.0)
    walking_frequencies = frequencies[walking]
    walking_amplitudes = amplitudes[walking]

    if len(walking_frequencies) == 0:
        continue

    step_frequency = walking_frequencies[np.argmax(walking_amplitudes)]
    segment_duration = len(segment) / fs_fourier
    total_steps_fourier += step_frequency * segment_duration

step_count_fourier = round(total_steps_fourier)


#GPS-datan käsittely
gps = df2.dropna(
    subset=['Latitude (°)', 'Longitude (°)', 'Time (s)']
).sort_values('Time (s)')

lat = np.radians(gps['Latitude (°)'].to_numpy())
lon = np.radians(gps['Longitude (°)'].to_numpy())

if len(gps) >= 2:
    dlat = np.diff(lat)
    dlon = np.diff(lon)

    haversine = (
        np.sin(dlat / 2)**2
        + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2)**2
    )

    distance_per_segment = 6371000 * 2 * np.arctan2(
        np.sqrt(haversine),
        np.sqrt(1 - haversine)
    )

    total_distance = np.sum(distance_per_segment)

    gps_time = (
        gps['Time (s)'].iloc[-1]
        - gps['Time (s)'].iloc[0]
    )

    average_speed = total_distance / gps_time if gps_time > 0 else 0
else:
    total_distance = 0
    gps_time = 0
    average_speed = 0

step_length_fourier = (
    total_distance / step_count_fourier
    if step_count_fourier > 0
    else 0
)


#tehospektritiheys
st.subheader('Suodatetun kiihtyvyyden tehospektritiheys')

psd_frequencies, psd = welch(
    df['acc_filt'],
    fs=fs_fourier,
    window='hann',
    nperseg=min(8192, len(df['acc_filt']))
)

psd_limit = (psd_frequencies >= 0) & (psd_frequencies <= 14)
psd_chart = pd.DataFrame({
    'Taajuus [Hz]': psd_frequencies[psd_limit],
    'Tehospektritiheys [(m/s^2)^2/Hz]': psd[psd_limit]
})

st.line_chart(
    psd_chart,
    x='Taajuus [Hz]',
    y='Tehospektritiheys [(m/s^2)^2/Hz]',
    x_label='Taajuus [Hz]',
    y_label='Tehospektritiheys [(m/s^2)^2/Hz]',
    height=300
)


#reitti kartalla
st.subheader('Kuljettu reitti kartalla')

if len(gps) >= 2:
    center_lat = gps['Latitude (°)'].mean()
    center_lon = gps['Longitude (°)'].mean()

    route_map = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=15
    )

    route = list(zip(
        gps['Latitude (°)'],
        gps['Longitude (°)']
    ))

    folium.PolyLine(
        route,
        color='blue',
        weight=5,
        opacity=0.8
    ).add_to(route_map)

    folium.Marker(route[0], tooltip='Lähtöpiste').add_to(route_map)
    folium.Marker(route[-1], tooltip='Päätepiste').add_to(route_map)

    st_folium(route_map, width=None, height=500)
else:
    st.warning('GPS-dataa ei ole riittävästi reitin piirtämiseen.')


# Tulokset
st.subheader('Mittauksen tulokset')

row1 = st.columns(2)
row1[0].metric('Askelmäärä (Fourier)', f'{step_count_fourier} askelta')
row1[1].metric('Keskinopeus (GPS)', f'{average_speed:.2f} m/s')

row2 = st.columns(2)
row2[0].metric('Kuljettu matka (GPS)', f'{total_distance:.2f} m')
row2[1].metric('Askelpituus (Fourier)', f'{step_length_fourier:.2f} m')
