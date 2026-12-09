import numpy as np

# bokeh imports
from bokeh.io import output_file, save
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, HoverTool, Select, TabPanel, Tabs
from bokeh.plotting import curdoc, figure

# ctapipe imports
from ctapipe.coordinates import EngineeringCameraFrame
from ctapipe.instrument import CameraGeometry
from ZODB import DB

from nectarchain.dqm.bokeh_app.camera_displays import (
    CameraDisplayNectarCAM,
    compile_hover_tool,
    compile_hover_tool_val_vs_id_or_sample,
    get_bad_pixels_position,
    make_camera_displays,
    set_bad_pixels_cap_value,
)
from nectarchain.dqm.bokeh_app.data_retrieval import (
    get_available_cameras_from_db_keys,
    get_run_ids_for_camera,
    get_rundata,
    refresh_run_options,
)
from nectarchain.dqm.bokeh_app.extract_data import categorize_source_data
from nectarchain.dqm.bokeh_app.timelines import make_timelines
from nectarchain.dqm.bokeh_app.trigger_timestamps import make_trigger_timestamps_vs_ids
from nectarchain.dqm.bokeh_app.waveforms import make_waveforms

geom = CameraGeometry.from_name("NectarCam-003")
geom = geom.transform_to(EngineeringCameraFrame())

test_dict = {
    "run1": {
        "START-TIMES": {
            "Run start time": np.array([1609459200]),  # 2021-01-01 00:00:00 UTC
            "First event": np.array([1609459260]),  # 2021-01-01 00:01:00 UTC
            "Last event": np.array([1609462800]),  # 2021-01-01 01:00:00 UTC
        },
        "mykey1": {
            "mysubkey1": np.random.normal(size=geom.n_pixels),
            "mysubkey2": np.random.normal(size=geom.n_pixels),
            "FOOPIXTIMELINE-HIGH": np.random.normal(size=1855),
        },
        "mykey2": {
            "mysubkey1": np.random.normal(size=geom.n_pixels),
            "mysubkey2": np.random.normal(size=geom.n_pixels),
            "FOOPIXTIMELINE-HIGH": np.random.normal(size=1855),
        },
        # BADPIX keys for testing
        "CAMERA-BADPIX-PED-PHY-OVEREVENTS-HIGH-GAIN": {
            "CAMERA-BadPix-PED-PHY-OverEVENTS-HIGH-GAIN": np.array(
                [0, 1, 2] + [0] * (geom.n_pixels - 3)
            ),
        },
        "CAMERA-BADPIX-PHY-OVEREVENTS-HIGH-GAIN": {
            "CAMERA-BadPix-PHY-OverEVENTS-HIGH-GAIN": np.array(
                [0, 1, 2] + [0] * (geom.n_pixels - 3)
            ),
        },
        "CAMERA-TEMPERATURE-TREND": {
            # 265 drawers, 5 time samples
            "CAMERA-TEMPERATURE-TREND": np.random.normal(size=(265, 5)),
        },
        # TODO: these two entries may actually need update
        # considering the conversion to UTC time
        # in the dedicated maker function
        "TRIGGER-EVENTS-PHY": {
            "Timestamps": np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
            "IDs": np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        },
        "TRIGGER-EVENTS-PED": {
            "Timestamps": np.array([2, 1, 3, 4, 5, 7, 6, 8, 9, 10]),
            "IDs": np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        },
    }
}
# Renders the second image incomplete
test_dict["run1"]["mykey2"]["mysubkey2"][10:20] = np.nan


def test_set_bad_pixels_cap_value():
    arr = np.array([0.0, 1.2, 0.0, 2.0])
    capped = set_bad_pixels_cap_value(arr.copy())
    assert np.all(capped <= 1.0)
    assert capped[1] == 1.0
    assert capped[3] == 1.0


def test_get_bad_pixels_position():
    source = test_dict["run1"]
    image_shape = (geom.n_pixels,)
    mask_high, mask_low = get_bad_pixels_position(source, image_shape)
    assert mask_high.shape == image_shape
    assert mask_low.shape == image_shape
    assert mask_high[1]
    assert mask_high[2]
    assert not mask_high[0]
    assert mask_low[1]
    assert mask_low[2]
    assert not mask_low[0]


def test_make_camera_displays():
    for runid in list(test_dict.keys()):
        categorized = categorize_source_data(test_dict[runid])
        make_camera_displays(
            camera_displays_data=categorized["camera_displays"], runid=runid
        )


def test_make_timelines():
    for runid in list(test_dict.keys()):
        categorized = categorize_source_data(test_dict[runid])
        make_timelines(timelines_data=categorized["timelines"], runid=runid)


def test_make_waveforms():
    for runid in list(test_dict.keys()):
        categorized = categorize_source_data(test_dict[runid])
        make_waveforms(waveforms_data=categorized["waveforms"], runid=runid)


def test_make_trigger_timestamps_vs_ids():
    for runid in list(test_dict.keys()):
        categorized = categorize_source_data(test_dict[runid])
        make_trigger_timestamps_vs_ids(
            trigger_events_data=categorized["trigger_events"], runid=runid
        )


def test_get_run_ids_for_camera():
    db = DB(None)
    conn = db.open()
    root = conn.root()

    # Test data with multiple cameras and runs
    test_keys = [
        "NectarCAM1_Run1000",
        "NectarCAM1_Run1001",
        "NectarCAM2_Run1000",
        "NectarCAM2_Run1002",
        "NectarCAM3_Run1003",
    ]

    for key in test_keys:
        root[key] = {"data": "dummy"}

    # Test extracting run ids for camera 1
    run_ids_cam01 = get_run_ids_for_camera(root, "1")
    assert len(run_ids_cam01) == 2
    assert "NectarCAM1_Run1000" in run_ids_cam01
    assert "NectarCAM1_Run1001" in run_ids_cam01

    # Test extracting run ids for camera 2
    run_ids_cam02 = get_run_ids_for_camera(root, "2")
    assert len(run_ids_cam02) == 2
    assert "NectarCAM2_Run1000" in run_ids_cam02
    assert "NectarCAM2_Run1002" in run_ids_cam02

    # Test extracting run ids for camera 3
    run_ids_cam03 = get_run_ids_for_camera(root, "3")
    assert len(run_ids_cam03) == 1
    assert "NectarCAM3_Run1003" in run_ids_cam03

    # Test with camera code that has no matches
    run_ids_cam99 = get_run_ids_for_camera(root, "99")
    assert len(run_ids_cam99) == 0
    assert isinstance(run_ids_cam99, list)


def test_get_available_cameras_from_db_keys():
    db = DB(None)
    conn = db.open()
    root = conn.root()

    # Test data with various key types
    test_keys = [
        "NectarCAM1_Run1000",
        "NectarCAM1_Run1001",
        "NectarCAM2_Run1000",
        "NectarCAM3_Run1003",
    ]

    for key in test_keys:
        root[key] = {"data": "dummy"}

    # Test that available cameras are correctly extracted
    available_cameras = get_available_cameras_from_db_keys(root)

    # Should return a set
    assert isinstance(available_cameras, set)

    # Should contain only the cameras, not the filtered keys
    assert "1" in available_cameras
    assert "2" in available_cameras
    assert "3" in available_cameras

    # Should have exactly 3 cameras
    assert len(available_cameras) == 3


def test_refresh_run_options():
    db = DB(None)
    conn = db.open()
    root = conn.root()

    # Test data with multiple cameras and runs
    test_keys = [
        "NectarCAM1_Run1000",
        "NectarCAM1_Run1001",
        "NectarCAM2_Run2000",
        "NectarCAM2_Run2001",
        "NectarCAM3_Run3000",
    ]

    for key in test_keys:
        root[key] = {"data": "dummy"}

    # Create Select widgets for each camera
    run_selects = {
        "1": Select(value="NectarCAM1_Run1000", title="Camera 1", options=[]),
        "2": Select(value="NectarCAM2_Run2000", title="Camera 2", options=[]),
        "3": Select(value="NectarCAM3_Run3000", title="Camera 3", options=[]),
    }

    available_cameras = ["1", "2", "3"]

    # Call refresh_run_options
    refresh_run_options(root, available_cameras, run_selects)

    # Verify that each Select widget has the correct runs
    # Camera 1 should have Run1000 and Run1001
    assert len(run_selects["1"].options) == 2
    assert "NectarCAM1_Run1000" in run_selects["1"].options
    assert "NectarCAM1_Run1001" in run_selects["1"].options

    # Camera 2 should have Run2000 and Run2001
    assert len(run_selects["2"].options) == 2
    assert "NectarCAM2_Run2000" in run_selects["2"].options
    assert "NectarCAM2_Run2001" in run_selects["2"].options

    # Camera 3 should have Run3000
    assert len(run_selects["3"].options) == 1
    assert "NectarCAM3_Run3000" in run_selects["3"].options

    # Verify runs are sorted in reverse order (newest first)
    assert run_selects["1"].options[0] == "NectarCAM1_Run1001"
    assert run_selects["1"].options[1] == "NectarCAM1_Run1000"


def test_refresh_run_options_with_new_runs():
    """Test that refresh_run_options correctly picks up newly added runs"""

    db = DB(None)
    conn = db.open()
    root = conn.root()

    # Initial runs
    initial_keys = [
        "NectarCAM1_Run1000",
        "NectarCAM1_Run1001",
    ]

    for key in initial_keys:
        root[key] = {"data": "initial"}

    # Create Select widget with initial options
    run_selects = {
        "1": Select(value="NectarCAM1_Run1000", title="Camera 1", options=initial_keys),
    }

    available_cameras = ["1"]

    # First refresh
    refresh_run_options(root, available_cameras, run_selects)
    assert len(run_selects["1"].options) == 2

    # Add a new run
    root["NectarCAM1_Run1002"] = {"data": "new"}

    # Second refresh should pick up the new run
    refresh_run_options(root, available_cameras, run_selects)
    assert len(run_selects["1"].options) == 3
    assert "NectarCAM1_Run1002" in run_selects["1"].options
    # Newest should be first
    assert run_selects["1"].options[0] == "NectarCAM1_Run1002"


def test_refresh_run_options_with_no_matching_runs():
    """Test refresh_run_options when a camera has no runs"""

    db = DB(None)
    conn = db.open()
    root = conn.root()

    # Only runs for camera 1
    test_keys = [
        "NectarCAM1_Run1000",
        "NectarCAM1_Run1001",
    ]

    for key in test_keys:
        root[key] = {"data": "dummy"}

    # Create Select widgets for cameras 1 and 2 (camera 2 has no runs)
    run_selects = {
        "1": Select(value="NectarCAM1_Run1000", title="Camera 1", options=[]),
        "2": Select(value=None, title="Camera 2", options=[]),
    }

    available_cameras = ["1", "2"]

    # Call refresh_run_options
    refresh_run_options(root, available_cameras, run_selects)

    # Camera 1 should have runs
    assert len(run_selects["1"].options) == 2

    # Camera 2 should have empty list
    assert len(run_selects["2"].options) == 0
    assert isinstance(run_selects["2"].options, list)


def test_refresh_run_options_with_status_display():
    """Test that refresh_run_options updates the refresh status Div"""
    from bokeh.models import Div

    db = DB(None)
    conn = db.open()
    root = conn.root()

    # Test data
    test_keys = [
        "NectarCAM1_Run1000",
        "NectarCAM1_Run1001",
        "NectarCAM1_Run1002",
    ]

    for key in test_keys:
        root[key] = {"data": "dummy"}

    # Create Select widgets and status Divs
    run_selects = {
        "1": Select(value="NectarCAM1_Run1000", title="Camera 1", options=[]),
    }
    refresh_statuses = {
        "1": Div(text=""),
    }

    available_cameras = ["1"]

    # Call refresh_run_options with status displays
    refresh_run_options(root, available_cameras, run_selects, refresh_statuses)

    # Verify Select was updated
    assert len(run_selects["1"].options) == 3

    # Verify status Div was updated
    assert "Runs last refreshed:" in refresh_statuses["1"].text
    assert "Available runs: 3" in refresh_statuses["1"].text
    # First call with no previous count should show 0 new runs
    assert "New since last refresh: 0" in refresh_statuses["1"].text


def test_refresh_run_options_with_delta():
    """Test that refresh_run_options correctly shows new runs delta"""
    from bokeh.models import Div

    db = DB(None)
    conn = db.open()
    root = conn.root()

    # Initial runs
    initial_keys = [
        "NectarCAM1_Run1000",
        "NectarCAM1_Run1001",
    ]

    for key in initial_keys:
        root[key] = {"data": "initial"}

    # Create Select widgets and status Divs
    run_selects = {
        "1": Select(value="NectarCAM1_Run1000", title="Camera 1", options=[]),
    }
    refresh_statuses = {
        "1": Div(text=""),
    }
    prev_run_counts = {}

    available_cameras = ["1"]

    # First refresh - establishes baseline
    refresh_run_options(
        root, available_cameras, run_selects, refresh_statuses, prev_run_counts
    )
    assert len(run_selects["1"].options) == 2
    assert "Available runs: 2" in refresh_statuses["1"].text
    assert "New since last refresh: 0" in refresh_statuses["1"].text

    # Add a new run
    root["NectarCAM1_Run1002"] = {"data": "new"}

    # Second refresh should show +1 new run
    refresh_run_options(
        root, available_cameras, run_selects, refresh_statuses, prev_run_counts
    )
    assert len(run_selects["1"].options) == 3
    assert "Available runs: 3" in refresh_statuses["1"].text
    assert "New since last refresh: 1" in refresh_statuses["1"].text

    # Add two more runs
    root["NectarCAM1_Run1003"] = {"data": "new"}
    root["NectarCAM1_Run1004"] = {"data": "new"}

    # Third refresh should show +2 new runs
    refresh_run_options(
        root, available_cameras, run_selects, refresh_statuses, prev_run_counts
    )
    assert len(run_selects["1"].options) == 5
    assert "Available runs: 5" in refresh_statuses["1"].text
    assert "New since last refresh: 2" in refresh_statuses["1"].text


def test_bokeh(tmp_path):
    db = DB(None)
    conn = db.open()
    root = conn.root()
    runids = sorted(list(test_dict.keys()))

    # Fill in-memory DB
    for runid in runids:
        root[runid] = test_dict[runid]

    runid = runids[-1]
    run_select = Select(value=runid, title="NectarCAM run number", options=runids)

    source = get_rundata(root, run_select.value)
    categorized = categorize_source_data(source)
    displays = make_camera_displays(categorized["camera_displays"], runid)
    timelines = make_timelines(categorized["timelines"], runid)
    waveforms = make_waveforms(categorized["waveforms"], runid)
    trig_timestamps = make_trigger_timestamps_vs_ids(
        categorized["trigger_events"], runid
    )

    camera_displays = [
        (
            column(
                [
                    column(
                        displays[parentkey][childkey][4],
                        # header with title and description
                        displays[parentkey][childkey][1],
                        # RangeSlider
                    ),
                    row(
                        displays[parentkey][childkey][0].figure,
                        displays[parentkey][childkey][2],
                        displays[parentkey][childkey][3],
                    ),
                    displays[parentkey][childkey][0].selected_pixel_waveform,
                ]
            )
            if len(displays[parentkey][childkey]) == 5
            else column(
                displays[parentkey][childkey][1],
                # header with title and description
                displays[parentkey][childkey][0].figure,
                displays[parentkey][childkey][0].selected_pixel_waveform,
            )
        )
        for parentkey in displays.keys()
        for childkey in displays[parentkey].keys()
    ]

    list_timelines = [
        column(timelines[parentkey][childkey][1], timelines[parentkey][childkey][0])
        for parentkey in timelines.keys()
        for childkey in timelines[parentkey].keys()
    ]

    list_waveforms = [
        column(waveforms[parentkey][childkey][1], waveforms[parentkey][childkey][0])
        for parentkey in waveforms.keys()
        for childkey in waveforms[parentkey].keys()
    ]

    list_trig_timestamps = [
        column(
            trig_timestamps[parentkey][1],
            trig_timestamps[parentkey][0],
        )
        for parentkey in trig_timestamps.keys()
    ]

    layout_camera_displays = column(
        camera_displays,
        sizing_mode="scale_width",
    )

    layout_timelines = column(
        list_timelines,
        sizing_mode="scale_width",
    )

    layout_waveforms = column(
        list_waveforms,
        sizing_mode="scale_width",
    )

    layout_trig_timestamps = column(
        list_trig_timestamps,
        sizing_mode="scale_width",
    )

    # Create different tabs
    tab_camera_displays = TabPanel(
        child=layout_camera_displays, title="Camera displays"
    )
    tab_timelines = TabPanel(child=layout_timelines, title="Timelines")

    tab_waveforms = TabPanel(child=layout_waveforms, title="Waveforms")

    tab_trig_timestamps = TabPanel(
        child=layout_trig_timestamps, title="Trigger Timestamps"
    )

    # Combine panels into tabs
    tabs = Tabs(
        tabs=[tab_camera_displays, tab_timelines, tab_waveforms, tab_trig_timestamps],
        sizing_mode="scale_width",
    )

    controls = row(run_select)

    page_layout = column([controls, tabs], sizing_mode="scale_width")

    curdoc().add_root(page_layout)
    curdoc().title = "NectarCAM Data Quality Monitoring web app"

    output_path = tmp_path / "test.html"
    output_file(output_path)
    save(curdoc(), filename=output_path)


def test_compile_hover_tool():
    from ctapipe.visualization.bokeh import CameraDisplay

    display = CameraDisplay(geometry=geom)
    display.image = np.random.normal(size=geom.n_pixels)

    result = compile_hover_tool(display, geom)

    # Verify the function returns a display object
    assert isinstance(result, CameraDisplay)

    # Verify datasource was populated with expected columns
    datasource_data = result.datasource.data
    expected_keys = [
        "pix_id",
        "pix_x",
        "pix_y",
        "cluster_n",
        "pix_id_in_cluster",
        "image",
    ]
    for key in expected_keys:
        assert key in datasource_data, f"Expected key '{key}' not found in datasource"

    # Verify data shapes and content
    assert len(datasource_data["pix_id"]) == geom.n_pixels
    assert len(datasource_data["pix_x"]) == geom.n_pixels
    assert len(datasource_data["pix_y"]) == geom.n_pixels
    assert len(datasource_data["cluster_n"]) == geom.n_pixels
    assert len(datasource_data["pix_id_in_cluster"]) == geom.n_pixels
    assert len(datasource_data["image"]) == geom.n_pixels

    # Verify HoverTool was added to the figure
    hover_tools = [tool for tool in result.figure.tools if isinstance(tool, HoverTool)]
    assert len(hover_tools) > 0, "No HoverTool found in figure"

    # Find the custom HoverTool we added
    custom_hover_tool = None
    for tool in hover_tools:
        if len(tool.tooltips) == 6:  # Our custom HoverTool has 6 tooltips
            custom_hover_tool = tool
            break

    assert (
        custom_hover_tool is not None
    ), "Custom HoverTool with expected tooltips not found"

    # Verify HoverTool has the expected tooltips
    tooltip_fields = [tooltip[0] for tooltip in custom_hover_tool.tooltips]
    expected_tooltip_fields = [
        "pix id",
        "pix # in cluster",
        "cluster #",
        "pix x pos",
        "pix y pos",
        "value",
    ]
    assert tooltip_fields == expected_tooltip_fields


def test_compile_hover_tool_val_vs_id_or_sample():
    fig = figure()
    data_source = ColumnDataSource(
        data=dict(pix_id=np.arange(10), value=np.random.normal(size=10))
    )
    scatter = fig.scatter(x="pix_id", y="value", source=data_source)

    result = compile_hover_tool_val_vs_id_or_sample(pixel_data=scatter, figure=fig)

    assert result is fig

    # Verify HoverTool was added to the figure
    hover_tools = [tool for tool in result.tools if isinstance(tool, HoverTool)]
    assert len(hover_tools) > 0, "No HoverTool found in figure"

    # Find the custom HoverTool we added
    custom_hover_tool = None
    for tool in hover_tools:
        if len(tool.tooltips) == 1:
            custom_hover_tool = tool
            break

    assert (
        custom_hover_tool is not None
    ), "Custom HoverTool with expected tooltip not found"

    # Verify the tooltip is correct
    tooltip_label = custom_hover_tool.tooltips[0][0]
    tooltip_value = custom_hover_tool.tooltips[0][1]
    assert tooltip_label == "(pix_id, value)"
    assert tooltip_value == "(@pix_id, @value)"

    # Verify the scatter plot is in the renderers
    assert scatter in custom_hover_tool.renderers


def test_camera_display_initialization():
    """Test CameraDisplayNectarCAM class initialization"""

    # Create a CameraDisplayNectarCAM instance
    display = CameraDisplayNectarCAM(geometry=geom)

    # Verify that it inherits from CameraDisplay
    from ctapipe.visualization.bokeh import CameraDisplay

    assert isinstance(display, CameraDisplay)

    # Verify that all custom attributes are initialized
    assert hasattr(display, "colorbar_label")
    assert hasattr(display, "figure_title")
    assert hasattr(display, "selected_pixel_waveform")
    assert hasattr(display, "camera_displays_data")
    assert hasattr(display, "parent_key")
    assert hasattr(display, "child_key")
    assert hasattr(display, "waveforms_data")

    # Verify initial values
    assert display.colorbar_label == ""
    assert display.figure_title == ""
    assert display.camera_displays_data is None
    assert display.parent_key is None
    assert display.child_key is None
    assert display.waveforms_data is None

    # Verify that selected_pixel_waveform is a bokeh row
    from bokeh.models.layouts import Row

    assert isinstance(display.selected_pixel_waveform, Row)


def test_camera_display_pixel_picker_callback_no_waveforms():
    """Test pixel_picker_callback when no waveforms_data is available"""

    # Create a CameraDisplayNectarCAM instance
    display = CameraDisplayNectarCAM(geometry=geom)
    display.image = np.random.normal(size=geom.n_pixels)
    display.figure_title = "Test Display"
    display.colorbar_label = "Test Units"

    # Set waveforms_data to None to test the no data case
    display.waveforms_data = None

    # Mock the logger to capture the warning message
    from unittest.mock import patch

    with patch("nectarchain.dqm.bokeh_app.camera_displays.logger") as mock_logger:
        # Call the pixel picker callback with some pixel indices
        display.pixel_picker_callback("indices", [], [0, 1, 2])

        # Verify that warning was logged
        mock_logger.warning.assert_called_once()
        warning_call = mock_logger.warning.call_args[0]
        assert "No waveform data found to add to the display" in warning_call[0]


def test_camera_display_pixel_picker_callback_with_waveforms():
    """Test pixel_picker_callback with waveforms_data available"""
    from bokeh.plotting import figure

    # Create a CameraDisplayNectarCAM instance
    display = CameraDisplayNectarCAM(geometry=geom)
    display.image = np.random.normal(size=geom.n_pixels)
    display.figure_title = "Test Display"
    display.colorbar_label = "Test Units"

    # Create mock waveforms data
    n_samples = 100
    n_pixels = geom.n_pixels

    # Create average waveforms
    avg_waveforms_dict = {
        "WF-PHY-AVERAGE-PIX-HIGH-GAIN": {
            "WF-PHY-AVERAGE-PIX-HIGH-GAIN": np.random.normal(size=n_samples)
        }
    }

    # Create all waveforms
    all_waveforms_dict = {
        "WF-PHY-HIGH-GAIN": {
            "WF-PHY-HIGH-GAIN": np.random.normal(size=(n_pixels, n_samples))
        }
    }

    display.waveforms_data = {"average": avg_waveforms_dict, "all": all_waveforms_dict}

    # Mock the labels.json file for y-axis labels
    import json
    from unittest.mock import mock_open, patch

    mock_labels_data = {
        "y_axis_labels_waveforms": {"WF-PHY-AVERAGE-PIX-HIGH-GAIN": "Test Label"}
    }

    # Mock the logger to capture info messages
    with patch(
        "nectarchain.dqm.bokeh_app.camera_displays.logger"
    ) as mock_logger, patch(
        "builtins.open", mock_open(read_data=json.dumps(mock_labels_data))
    ):
        # Call the pixel picker callback with a pixel index
        display.pixel_picker_callback("indices", [], [0])

        # Verify that info messages were logged
        assert (
            mock_logger.info.call_count >= 2
        )  # At least one for pixel value, one for adding to display

        # Check the selected_pixel_waveform children were populated
        assert len(display.selected_pixel_waveform.children) > 0

        # Verify that the first child is a Column containing a figure
        first_child = display.selected_pixel_waveform.children[0]
        from bokeh.models.layouts import Column

        assert isinstance(first_child, Column)

        # The figure is the second child of the column (after the export row)
        waveform_figure = first_child.children[1]
        assert isinstance(waveform_figure, figure)

        # Verify the figure has the expected properties
        assert "selected pixel 0" in waveform_figure.title.text


def test_camera_display_pixel_picker_callback_mixed_waveforms():
    """Test pixel_picker_callback with mixed PHY and PED waveforms"""

    # Create a CameraDisplayNectarCAM instance
    display = CameraDisplayNectarCAM(geometry=geom)
    display.image = np.random.normal(size=geom.n_pixels)
    display.figure_title = "Test Display"
    display.colorbar_label = "Test Units"

    # Create mock waveforms data with both PHY and PED
    n_samples = 50
    n_pixels = geom.n_pixels

    avg_waveforms_dict = {
        "WF-PHY-AVERAGE-PIX-HIGH-GAIN": {
            "WF-PHY-AVERAGE-PIX-HIGH-GAIN": np.random.normal(size=n_samples)
        },
        "WF-PED-AVERAGE-PIX-HIGH-GAIN": {
            "WF-PED-AVERAGE-PIX-HIGH-GAIN": np.random.normal(size=n_samples)
        },
    }

    all_waveforms_dict = {
        "WF-PHY-HIGH-GAIN": {
            "WF-PHY-HIGH-GAIN": np.random.normal(size=(n_pixels, n_samples))
        },
        "WF-PED-HIGH-GAIN": {
            "WF-PED-HIGH-GAIN": np.random.normal(size=(n_pixels, n_samples))
        },
    }

    display.waveforms_data = {"average": avg_waveforms_dict, "all": all_waveforms_dict}

    # Mock the labels.json file
    import json
    from unittest.mock import mock_open, patch

    mock_labels_data = {
        "y_axis_labels_waveforms": {
            "WF-PHY-AVERAGE-PIX-HIGH-GAIN": "Physics Label",
            "WF-PED-AVERAGE-PIX-HIGH-GAIN": "Pedestal Label",
        }
    }

    with patch("nectarchain.dqm.bokeh_app.camera_displays.logger"), patch(
        "builtins.open", mock_open(read_data=json.dumps(mock_labels_data))
    ):
        # Call the pixel picker callback
        display.pixel_picker_callback("indices", [], [5])

        # Check that waveforms for both PHY and PED were created
        assert len(display.selected_pixel_waveform.children) == 2

        # Verify the titles contain the expected keys
        # Each child is a Column, and the figure is the second child (index 1)
        titles = [
            child.children[1].title.text
            for child in display.selected_pixel_waveform.children
        ]
        assert any("WF-PHY" in title for title in titles)
        assert any("WF-PED" in title for title in titles)


def test_make_trigger_timestamps_vs_ids_export():
    for runid in list(test_dict.keys()):
        categorized = categorize_source_data(test_dict[runid])
        result = make_trigger_timestamps_vs_ids(
            trigger_events_data=categorized["trigger_events"], runid=runid
        )
        for _, (fig, header_col) in result.items():
            buttons = header_col.children[1].children
            assert [b.label for b in buttons] == ["Export CSV"]
            assert any(fig.id in cls for cls in fig.css_classes)


def test_make_timelines_export():
    for runid in list(test_dict.keys()):
        categorized = categorize_source_data(test_dict[runid])
        result = make_timelines(timelines_data=categorized["timelines"], runid=runid)
        for parentkey in result.keys():
            for childkey, (fig, header_col) in result[parentkey].items():
                buttons = header_col.children[1].children
                assert [b.label for b in buttons] == ["Export CSV"]
                assert any(fig.id in cls for cls in fig.css_classes)


def test_make_waveforms_export():
    for runid in list(test_dict.keys()):
        categorized = categorize_source_data(test_dict[runid])
        result = make_waveforms(waveforms_data=categorized["waveforms"], runid=runid)
        for parentkey in result.keys():
            for childkey, (fig, header_col) in result[parentkey].items():
                buttons = header_col.children[1].children
                assert [b.label for b in buttons] == ["Export CSV"]
                assert any(fig.id in cls for cls in fig.css_classes)


def test_make_camera_displays_export():
    for runid in list(test_dict.keys()):
        categorized = categorize_source_data(test_dict[runid])
        result = make_camera_displays(
            camera_displays_data=categorized["camera_displays"], runid=runid
        )
        for parentkey in result.keys():
            for childkey, displays_to_show in result[parentkey].items():
                # The last element in displays_to_show is the header column
                header_col = displays_to_show[-1]
                # The first element is the camera_display, get its figure
                fig = displays_to_show[0].figure
                buttons = header_col.children[1].children
                assert [b.label for b in buttons] == ["Export CSV"]
                assert any(fig.id in cls for cls in fig.css_classes)
