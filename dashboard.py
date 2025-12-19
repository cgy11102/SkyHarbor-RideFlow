import streamlit as st
import pandas as pd
from PIL import Image
from datetime import datetime, timedelta
import os
import time

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    IMAGE_COORDS_AVAILABLE = True
except ImportError:
    IMAGE_COORDS_AVAILABLE = False
    st.warning("⚠️ `streamlit-image-coordinates` not installed. Install with: `pip install streamlit-image-coordinates`")

# Page configuration
st.set_page_config(
    page_title="Parking Lot Status Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CONFIGURATION: PLATE DIMENSIONS
# ============================================================================
# License plate image dimensions (width, height) in pixels
# Adjust this to match the size of the gray boxes in your map.png
# Based on image size of 1551x1171, typical slot size might be around 80-120 pixels
PLATE_DIMENSIONS = (100, 50)  # (width, height) - adjust based on your map

# ============================================================================
# DATA LOADING FUNCTIONS
# ============================================================================

@st.cache_data
def load_data():
    """Load the ride_hailing dataset from Excel file"""
    try:
        df = pd.read_excel('ride_hailing.xlsx', sheet_name=0)
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

@st.cache_data
def load_slot_coordinates(df, image_height=None):
    """
    Load slot coordinates from the dataset.
    Extracts unique (x, y) coordinates for each slot_id.
    Y coordinates are flipped vertically (y = image_height - y).
    
    Args:
        df: DataFrame with columns 'slot_id', 'x', 'y'
        image_height: Height of the image in pixels (for vertical flipping)
    
    Returns:
        Dictionary mapping slot_id to (x, y) coordinates with flipped y
    """
    if df.empty or 'slot_id' not in df.columns or 'x' not in df.columns or 'y' not in df.columns:
        return {}
    
    # Filter out rows with missing coordinates
    df_coords = df[df['x'].notna() & df['y'].notna()].copy()
    
    if df_coords.empty:
        return {}
    
    # Get the first occurrence of each slot_id (coordinates should be consistent)
    slot_coords = df_coords.groupby('slot_id')[['x', 'y']].first()
    
    # Convert to dictionary with integer keys and tuple values
    coordinates = {}
    for slot_id, row in slot_coords.iterrows():
        x = int(row['x'])
        y = int(row['y'])
        
        # Flip y coordinate vertically if image_height is provided
        if image_height is not None:
            y = image_height - y
        
        coordinates[int(slot_id)] = (x, y)
    
    return coordinates

@st.cache_data
def load_map():
    """Load the background map image"""
    try:
        return Image.open('map.png')
    except Exception as e:
        st.error(f"Error loading map: {e}")
        return None

def load_plate_image(license_plate_number):
    """Load a license plate image from the plates folder"""
    if pd.isna(license_plate_number):
        return None
    
    plate_filename = f"{str(license_plate_number).strip()}.png"
    plate_path = os.path.join('plates', plate_filename)
    
    if os.path.exists(plate_path):
        try:
            return Image.open(plate_path)
        except Exception as e:
            st.warning(f"Could not load plate image: {plate_path}")
            return None
    return None

# ============================================================================
# DATA PREPROCESSING
# ============================================================================

def preprocess_data(df):
    """Filter and sort data for 6:00 PM - 6:59 PM timeframe"""
    # Identify time column
    time_col = None
    for col in df.columns:
        if 'time' in col.lower() or 'timestamp' in col.lower() or 'date' in col.lower():
            time_col = col
            break
    
    if time_col is None:
        # Try to find datetime column
        for col in df.columns:
            if df[col].dtype == 'datetime64[ns]':
                time_col = col
                break
    
    if time_col is None:
        st.error("Could not identify time column in the dataset.")
        return None, None, None
    
    # Convert to datetime
    df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
    
    # Filter for 6:00 PM - 6:59 PM (18:00 - 18:59)
    df_filtered = df[
        (df[time_col].dt.hour == 18) & 
        (df[time_col].dt.minute < 60)
    ].copy()
    
    # Sort chronologically
    df_filtered = df_filtered.sort_values(time_col).reset_index(drop=True)
    
    # Get unique times
    unique_times = sorted(df_filtered[time_col].unique())
    
    return df_filtered, time_col, unique_times

# ============================================================================
# IMAGE COMPOSITION FUNCTION
# ============================================================================

def create_parking_lot_image(base_map, current_data, slot_col, license_col, slot_coordinates):
    """
    Create a composited image showing the parking lot with license plates overlaid.
    Plates are centered on the coordinates defined in slot_coordinates.
    Coordinates are in actual image pixels.
    
    Args:
        base_map: PIL Image of the base map
        current_data: DataFrame with current time's data
        slot_col: Column name for slot_id
        license_col: Column name for license_plate_number
        slot_coordinates: Dictionary mapping slot_id to (x, y) coordinates
    
    Returns:
        PIL Image with license plates overlaid
    """
    # Create a copy of the base map
    composite = base_map.copy()
    
    if len(current_data) == 0 or slot_col is None or not slot_coordinates:
        return composite
    
    # Process each occupied slot
    for idx, row in current_data.iterrows():
        slot_id = row[slot_col]
        
        if pd.isna(slot_id) or int(slot_id) not in slot_coordinates:
            continue
        
        # Get coordinates for this slot (center point in actual image pixels)
        center_x, center_y = slot_coordinates[int(slot_id)]
        
        # Get license plate number
        license_plate = None
        if license_col and license_col in row:
            license_plate = row[license_col]
        
        # Load and resize license plate image
        if license_plate is not None:
            plate_img = load_plate_image(license_plate)
            
            if plate_img is not None:
                # Resize plate image to PLATE_DIMENSIONS
                plate_resized = plate_img.resize(PLATE_DIMENSIONS, Image.Resampling.LANCZOS)
                
                # Calculate top-left corner to center the plate on the coordinate
                paste_x = center_x - PLATE_DIMENSIONS[0] // 2
                paste_y = center_y - PLATE_DIMENSIONS[1] // 2
                
                # Ensure coordinates are within image bounds
                paste_x = max(0, min(paste_x, composite.width - PLATE_DIMENSIONS[0]))
                paste_y = max(0, min(paste_y, composite.height - PLATE_DIMENSIONS[1]))
                
                # Paste with alpha channel support if available
                if plate_resized.mode == 'RGBA':
                    composite.paste(plate_resized, (int(paste_x), int(paste_y)), plate_resized)
                else:
                    composite.paste(plate_resized, (int(paste_x), int(paste_y)))
    
    return composite

# ============================================================================
# CALIBRATION MODE FUNCTIONS
# ============================================================================

def format_coordinates_dict(clicked_points):
    """Format clicked points as a Python dictionary string"""
    if not clicked_points:
        return "{}"
    
    lines = []
    for slot_id, (x, y) in sorted(clicked_points.items()):
        lines.append(f"    {slot_id}: ({x}, {y})")
    
    return "{\n" + ",\n".join(lines) + "\n}"

def convert_display_to_actual_coords(display_x, display_y, display_width, display_height, actual_width, actual_height):
    """
    Convert coordinates from displayed image size to actual image size.
    
    Args:
        display_x, display_y: Coordinates from streamlit-image-coordinates (display pixels)
        display_width, display_height: Size of the displayed image
        actual_width, actual_height: Actual size of the image file
    
    Returns:
        (actual_x, actual_y) in actual image pixels
    """
    # Handle edge cases
    if display_width <= 0 or display_height <= 0:
        return int(display_x), int(display_y)
    
    # Calculate scale factors
    scale_x = actual_width / display_width
    scale_y = actual_height / display_height
    
    # Convert coordinates
    actual_x = int(display_x * scale_x)
    actual_y = int(display_y * scale_y)
    
    # Clamp to image bounds
    actual_x = max(0, min(actual_x, actual_width - 1))
    actual_y = max(0, min(actual_y, actual_height - 1))
    
    return actual_x, actual_y

# ============================================================================
# MAIN APPLICATION
# ============================================================================

# Initialize session state
if 'current_time_index' not in st.session_state:
    st.session_state.current_time_index = 0
if 'selected_time' not in st.session_state:
    st.session_state.selected_time = None
if 'calibration_mode' not in st.session_state:
    st.session_state.calibration_mode = False
if 'calibration_clicks' not in st.session_state:
    st.session_state.calibration_clicks = {}  # {slot_id: (x, y)}
if 'current_slot_id' not in st.session_state:
    st.session_state.current_slot_id = 1
if 'image_display_size' not in st.session_state:
    st.session_state.image_display_size = None  # (width, height) of displayed image
if 'is_playing' not in st.session_state:
    st.session_state.is_playing = False
if 'last_frame_time' not in st.session_state:
    st.session_state.last_frame_time = time.time()
if 'frame_duration' not in st.session_state:
    st.session_state.frame_duration = 2.0  # 2 seconds per frame

# Load data and map
df = load_data()
map_img = load_map()

if df.empty or map_img is None:
    st.error("Failed to load data or map. Please check the files.")
    st.stop()

# Get actual image dimensions (needed for coordinate flipping)
ACTUAL_IMAGE_WIDTH = map_img.width
ACTUAL_IMAGE_HEIGHT = map_img.height

# Load slot coordinates from dataset (y coordinates will be flipped vertically)
SLOT_COORDINATES = load_slot_coordinates(df, ACTUAL_IMAGE_HEIGHT)

if not SLOT_COORDINATES:
    st.warning("⚠️ No slot coordinates found in dataset. Please ensure the dataset contains 'slot_id', 'x', and 'y' columns.")
    # Fallback to empty dict - calibration mode can be used to set coordinates
else:
    st.session_state.slot_coords_loaded = True

# Preprocess data
df_filtered, time_col, unique_times = preprocess_data(df)

if df_filtered is None or len(unique_times) == 0:
    st.warning("No data found for 6:00 PM - 6:59 PM time range.")
    st.stop()

# Identify column names
slot_col = None
license_col = None
vehicle_pos_col = None

for col in df.columns:
    col_lower = col.lower()
    if 'slot' in col_lower and 'id' in col_lower:
        slot_col = col
    elif 'license' in col_lower and 'plate' in col_lower:
        license_col = col
    elif 'vehicle' in col_lower and 'position' in col_lower:
        vehicle_pos_col = col

# Fallback: try common variations
if slot_col is None:
    for col in df.columns:
        if 'slot' in col.lower() or col.lower() == 'slot_id':
            slot_col = col
            break

if license_col is None:
    for col in df.columns:
        if 'license' in col.lower() or 'plate' in col.lower():
            license_col = col
            break

# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.header("🎮 Controls")
    
    # Display actual image dimensions
    st.info(f"📐 **Image Size:** {ACTUAL_IMAGE_WIDTH} × {ACTUAL_IMAGE_HEIGHT} pixels")
    
    # Display loaded coordinates info
    if SLOT_COORDINATES:
        st.success(f"✅ **Loaded {len(SLOT_COORDINATES)} slot coordinates from dataset**")
    else:
        st.warning("⚠️ **No coordinates loaded** - Use Calibration Mode to set coordinates")
    
    # Calibration Mode Toggle
    st.divider()
    calibration_mode = st.checkbox(
        "🔧 Enable Calibration Mode",
        value=st.session_state.calibration_mode,
        help="Click on the map to record coordinates for each parking slot (overrides dataset coordinates)"
    )
    st.session_state.calibration_mode = calibration_mode
    
    if calibration_mode:
        st.info("**Calibration Mode Active**\n\n1. Enter slot number below\n2. Click on the center of that slot on the map\n3. Coordinates will be converted to actual image pixels\n4. Repeat for all 24 slots\n\n*Note: Calibration coordinates will override dataset coordinates*")
        
        # Slot ID selector for calibration
        slot_selector = st.number_input(
            "Slot ID to Calibrate",
            min_value=1,
            max_value=24,
            value=st.session_state.current_slot_id,
            step=1
        )
        st.session_state.current_slot_id = slot_selector
        
        # Clear calibration data button
        if st.button("🗑️ Clear All Calibration Data"):
            st.session_state.calibration_clicks = {}
            st.rerun()
        
        st.divider()
        
        # Display clicked coordinates
        if st.session_state.calibration_clicks:
            st.subheader("📋 Recorded Coordinates")
            st.code(format_coordinates_dict(st.session_state.calibration_clicks), language="python")
            
            if st.button("📋 Copy to Clipboard"):
                st.code(format_coordinates_dict(st.session_state.calibration_clicks), language="python")
                st.info("💡 **Note:** Coordinates are now loaded from the dataset. Calibration mode coordinates are stored in session state and will override dataset coordinates during this session.")
    
    st.divider()
    
    # Time slider (only show if not in calibration mode)
    if not calibration_mode:
        st.header("⏰ Time Selector")
        time_labels = [t.strftime("%H:%M:%S") if isinstance(t, pd.Timestamp) else str(t) 
                       for t in unique_times]
        
        # Play/Pause buttons
        col_btn1, col_btn2 = st.columns([1, 1])
        with col_btn1:
            if st.button("▶️ Play", use_container_width=True, disabled=st.session_state.is_playing):
                st.session_state.is_playing = True
                st.session_state.last_frame_time = time.time()
                st.rerun()
        with col_btn2:
            if st.button("⏸️ Pause", use_container_width=True, disabled=not st.session_state.is_playing):
                st.session_state.is_playing = False
                st.rerun()
        
        selected_index = st.slider(
            "Select Time (Minute by Minute)",
            min_value=0,
            max_value=len(unique_times) - 1,
            value=st.session_state.current_time_index,
            format="%s"
        )
        
        # If slider was manually changed, pause playback
        if selected_index != st.session_state.current_time_index:
            st.session_state.is_playing = False
        
        if selected_index < len(time_labels):
            st.session_state.selected_time = unique_times[selected_index]
            st.session_state.current_time_index = selected_index
            st.write(f"**Selected Time:** {time_labels[selected_index]}")
        
        # Display play status
        if st.session_state.is_playing:
            st.info("🟢 **Playing** - Frames advance automatically every 2 seconds")
        else:
            st.info("⏸️ **Paused** - Use slider or click Play to start")
        
        st.divider()
        
        # Vehicle details section
        st.header("🚗 Vehicle Details")
        
        if st.session_state.selected_time is not None:
            current_data = df_filtered[df_filtered[time_col] == st.session_state.selected_time]
            
            if len(current_data) > 0:
                st.write(f"**Active Vehicles:** {len(current_data)}")
                
                # Display vehicle details
                for idx, row in current_data.iterrows():
                    slot_id = row[slot_col] if slot_col else "N/A"
                    license_plate = row[license_col] if license_col else "N/A"
                    
                    with st.expander(f"Slot {slot_id} - {license_plate}"):
                        # Display slot information
                        st.write(f"**Slot ID:** {slot_id}")
                        
                        if license_col:
                            st.write(f"**License Plate:** {license_plate}")
                        
                        # Display entry time
                        if time_col:
                            entry_time = row[time_col]
                            if isinstance(entry_time, pd.Timestamp):
                                st.write(f"**Entry Time:** {entry_time.strftime('%H:%M:%S')}")
                            else:
                                st.write(f"**Entry Time:** {entry_time}")
                        
                        # Display license plate image
                        if license_col and pd.notna(license_plate):
                            plate_img = load_plate_image(license_plate)
                            if plate_img:
                                st.image(plate_img, caption=f"License Plate: {license_plate}", 
                                       use_container_width=True)
                            else:
                                st.write(f"*Plate image not found for {license_plate}*")
            else:
                st.write("No vehicles at selected time")
        else:
            st.write("Select a time to view vehicle details")

# ============================================================================
# MAIN DASHBOARD
# ============================================================================

st.title("🅿️ Parking Lot Status Dashboard")
st.caption("Time Range: 6:00 PM - 6:59 PM")

# Calibration Mode Display
if calibration_mode:
    st.info(f"🔧 **Calibration Mode**: Click on the map to record coordinates. Select slot number in sidebar first.\n\n**Actual Image Size:** {ACTUAL_IMAGE_WIDTH} × {ACTUAL_IMAGE_HEIGHT} pixels")
    
    if IMAGE_COORDS_AVAILABLE:
        # Display map with click detection
        # streamlit-image-coordinates returns coordinates relative to the displayed image
        # We need to convert these to actual image pixel coordinates
        clicked_coords = streamlit_image_coordinates(
            value=map_img,
            key="calibration_map"
        )
        
        if clicked_coords is not None:
            display_x = clicked_coords.get("x", 0)
            display_y = clicked_coords.get("y", 0)
            
            # Get the displayed image dimensions from the component
            # The component returns the actual displayed size
            display_width = clicked_coords.get("width", ACTUAL_IMAGE_WIDTH)
            display_height = clicked_coords.get("height", ACTUAL_IMAGE_HEIGHT)
            
            # Convert from display coordinates to actual image coordinates
            # This handles any scaling that Streamlit applies
            actual_x, actual_y = convert_display_to_actual_coords(
                display_x, display_y,
                display_width, display_height,
                ACTUAL_IMAGE_WIDTH, ACTUAL_IMAGE_HEIGHT
            )
            
            # Store the coordinate for the current slot
            current_slot = st.session_state.current_slot_id
            st.session_state.calibration_clicks[current_slot] = (actual_x, actual_y)
            
            st.success(f"✅ Recorded Slot {current_slot} at ({actual_x}, {actual_y}) [Actual Image Pixels]\nDisplay: ({display_x}, {display_y}) on {display_width}×{display_height}")
            st.rerun()
    else:
        st.error("Please install `streamlit-image-coordinates`: `pip install streamlit-image-coordinates`")
        st.image(map_img, use_container_width=True, caption="Map (click detection unavailable)")
    
    # Show current calibration status
    if st.session_state.calibration_clicks:
        st.subheader("📊 Calibration Progress")
        total_slots = 24
        calibrated = len(st.session_state.calibration_clicks)
        st.progress(calibrated / total_slots)
        st.write(f"**Calibrated:** {calibrated} / {total_slots} slots")
        
        # Show formatted dictionary
        st.subheader("📋 Calibration Coordinates")
        st.code(format_coordinates_dict(st.session_state.calibration_clicks), language="python")
        st.info("💡 **Note:** These calibration coordinates override the dataset coordinates for this session. Dataset coordinates are loaded automatically from the 'x' and 'y' columns.")
        
        # Show coordinate bounds check
        if st.session_state.calibration_clicks:
            all_x = [x for _, (x, y) in st.session_state.calibration_clicks.items()]
            all_y = [y for _, (x, y) in st.session_state.calibration_clicks.items()]
            min_x, max_x = min(all_x), max(all_x)
            min_y, max_y = min(all_y), max(all_y)
            st.write(f"**Coordinate Range:** X: [{min_x}, {max_x}], Y: [{min_y}, {max_y}]")
            st.write(f"**Image Bounds:** X: [0, {ACTUAL_IMAGE_WIDTH}], Y: [0, {ACTUAL_IMAGE_HEIGHT}]")

# Normal Dashboard Mode
else:
    # Get data for current selected time
    if st.session_state.selected_time is not None:
        current_time_data = df_filtered[df_filtered[time_col] == st.session_state.selected_time]
    else:
        current_time_data = pd.DataFrame()
        if len(unique_times) > 0:
            st.session_state.selected_time = unique_times[0]
            current_time_data = df_filtered[df_filtered[time_col] == st.session_state.selected_time]

    # Determine which coordinates to use (calibration overrides dataset)
    active_coordinates = SLOT_COORDINATES.copy()
    if st.session_state.calibration_clicks:
        # Merge calibration coordinates, overriding dataset coordinates
        active_coordinates.update(st.session_state.calibration_clicks)
    
    # Create composited image
    composite_image = create_parking_lot_image(
        map_img, 
        current_time_data, 
        slot_col, 
        license_col,
        active_coordinates
    )

    # Display current time and status
    if st.session_state.selected_time is not None:
        time_str = st.session_state.selected_time.strftime("%H:%M:%S") if isinstance(
            st.session_state.selected_time, pd.Timestamp) else str(st.session_state.selected_time)
        
        occupied_count = len(current_time_data)
        
        # Status box
        st.markdown(f"""
        <div style="background-color: #1e1e1e; padding: 15px; border-radius: 10px; margin-bottom: 20px;">
            <h3 style="color: white; margin: 0;">Parking Lot Status - {time_str}</h3>
            <p style="color: white; margin: 5px 0 0 0;">Occupied: {occupied_count} slots</p>
        </div>
        """, unsafe_allow_html=True)

    # Display the composited image
    st.image(composite_image, use_container_width=True, caption="Parking Lot Visualization")

    # ============================================================================
    # STATISTICS SECTION
    # ============================================================================

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Slots", "24")

    with col2:
        occupied = len(current_time_data) if len(current_time_data) > 0 else 0
        st.metric("Occupied", occupied)

    with col3:
        available = 24 - occupied
        st.metric("Available", available)

    with col4:
        occupancy_rate = (occupied / 24 * 100) if occupied > 0 else 0.0
        st.metric("Occupancy Rate", f"{occupancy_rate:.1f}%")

# ============================================================================
# AUTO-ADVANCE LOGIC (for playback)
# ============================================================================
# Handle automatic frame advancement when playing
# This runs at the end after all content is rendered
if not calibration_mode and st.session_state.is_playing and len(unique_times) > 0:
    # Sleep for 2 seconds to display the current frame
    time.sleep(st.session_state.frame_duration)
    
    # Advance to next frame
    next_index = (st.session_state.current_time_index + 1) % len(unique_times)
    st.session_state.current_time_index = next_index
    st.session_state.selected_time = unique_times[next_index]
    st.session_state.last_frame_time = time.time()
    
    # Rerun to show next frame
    st.rerun()