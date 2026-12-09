import time

# bokeh imports
from bokeh.layouts import column, row
from bokeh.models import Div, Select, TabPanel, Tabs
from bokeh.plotting import curdoc

# ctapipe imports
from ctapipe.coordinates import EngineeringCameraFrame
from ctapipe.instrument import CameraGeometry

from nectarchain.dqm.bokeh_app.camera_displays import (
    make_camera_displays,
    update_camera_displays,
)
from nectarchain.dqm.bokeh_app.data_retrieval import (
    get_available_cameras_from_db_keys,
    get_run_ids_for_camera,
    get_rundata,
    refresh_run_options,
)

# import categorize_source_data
from nectarchain.dqm.bokeh_app.extract_data import categorize_source_data
from nectarchain.dqm.bokeh_app.logging_config import setup_logger
from nectarchain.dqm.bokeh_app.mongodb_explorer import MongoExplorer
from nectarchain.dqm.bokeh_app.timelines import make_timelines, update_timelines
from nectarchain.dqm.bokeh_app.trigger_timestamps import (
    make_trigger_timestamps_vs_ids,
    update_trigger_timestamps_vs_ids,
)
from nectarchain.dqm.bokeh_app.waveforms import make_waveforms, update_waveforms
from nectarchain.dqm.db_utils import DQMDB

geom = CameraGeometry.from_name("NectarCam-003")
geom = geom.transform_to(EngineeringCameraFrame())

logger = setup_logger()


def get_layout_per_camera(source, runids, camera_code):
    """Build the per-camera dashboard layout for a given run and camera.

    Parameters
    ----------
    source : dict
        Data source dictionary containing camera and waveform data.
    runids : list of str
        Available run identifiers for the run selector widget.
    camera_code : str
        Camera code string used to select the relevant data subset.

    Returns
    -------
    column
        A Bokeh column layout containing the run selector and camera display tabs.
    """

    def update(attr, old, new):
        """Callback that refreshes the dashboard whenever the selected run changes.

        Reset plots with helper functions for update
        and new data from `get_rundata`, and update the page_layout

        Parameters
        ----------
        attr : str
            Name of the Bokeh property that triggered the callback.
            For this widget it is always ``"value"``.
        old : str
            The previous value before the user made a new selection.
            Useful for diff-checking or logging.
        new : str
            The newly selected value (run identifier).
            This is the value needed to load fresh data.

        Returns
        -------
        None
            The function updates the global `page_layout` in place by replacing
            its second child with a new `Tabs` container built from the refreshed
            data sources.

        Notes
        -----
        * `new` and `run_select.value` are equivalent inside the callback,
        so you can use either.  Using `new` avoids an extra attribute lookup.
        * The callback must accept exactly three positional arguments because
        Bokeh always supplies `attr`, `old` and `new` when invoking
        `on_change` handlers.
        """

        runid = new

        requested_at_time = time.time()
        logger.info(f"Requested to display information for run: {runid}")
        source = get_rundata(db, runid)
        categorized = categorize_source_data(source)

        tab_camera_displays = update_camera_displays(
            categorized["camera_displays"],
            runid,
            waveforms_data=categorized["waveforms"],
        )
        tab_timelines = update_timelines(categorized["timelines"], runid)
        tab_waveforms = update_waveforms(categorized["waveforms"], runid)
        tab_trig_timestamps = update_trigger_timestamps_vs_ids(
            categorized["trigger_events"], runid
        )
        # Get times - use categorized if available, otherwise fall back to get_run_times
        times = categorized.get("times", [None, None, None])
        if times[0] is None:
            run_start_time_dt, first_event_time_dt, last_event_time_dt = [
                "Not provided",
                "Not provided",
                "Not provided",
            ]
        else:
            run_start_time_dt, first_event_time_dt, last_event_time_dt = times

        run_times_string = Div(
            text=f"""
            <div style="
                background-color: #f0f8ff;
                border-radius: 10px;
                padding: 10px;
                width: fit-content;
                font-size: 14px;
            ">
                <p>Now displayed run: <strong>{runid}</strong></p>
                <p>Run start time: {run_start_time_dt}</p>
                <p>First event recorded at: {first_event_time_dt}</p>
                <p>Last event recorded at: {last_event_time_dt}</p>
            </div>
            """
        )

        # Combine panels into tabs
        tabs = Tabs(
            tabs=[
                tab_camera_displays,
                tab_timelines,
                tab_waveforms,
                tab_trig_timestamps,
            ],
            sizing_mode="scale_width",
        )

        page_layout.children[1] = tabs
        page_layout.children[0].children[1] = run_times_string

        request_processed = time.time() - requested_at_time
        logger.info(
            f"Updated layouts and TabPanel objects for tabs in {request_processed:.2f}s"
        )

    # First, get the run id with the most populated result dictionary
    # On the full DB, this takes an awful lot of time, and saturates the RAM on the host
    # VM (gets OoM killed)
    # run_dict_lengths = [len(db[r]) for r in runids]
    # runid = runids[np.argmax(run_dict_lengths)]
    # runid = "NectarCAMQM_Run6310"
    runid = runids[0]
    logger.info(f"We will start with run {runid}, in camera {camera_code}")

    logger.info("Defining Select")
    # runid_input = NumericInput(value=db.root.keys()[-1], title="NectarCAM run number")
    # run_select = Select(value=runid, title="NectarCAM run number", options=runids)
    run_select = Select(
        value=runid,
        title=f"NectarCAM {camera_code} run number",
        options=runids,
        css_classes=["select"],
    )

    logger.info(f"Getting data for run {run_select.value}")

    requested_at_time = time.time()
    source = get_rundata(db, run_select.value)
    categorized = categorize_source_data(source)
    displays = make_camera_displays(
        categorized["camera_displays"], runid, waveforms_data=categorized["waveforms"]
    )
    timelines = make_timelines(categorized["timelines"], runid)
    waveforms = make_waveforms(categorized["waveforms"], runid)
    trig_timestamps = make_trigger_timestamps_vs_ids(
        categorized["trigger_events"], runid
    )
    # Get times - use categorized if available, otherwise fall back to get_run_times
    times = categorized.get("times", [None, None, None])
    if times[0] is None:
        run_start_time_dt, first_event_time_dt, last_event_time_dt = [
            "Not provided",
            "Not provided",
            "Not provided",
        ]
    else:
        run_start_time_dt, first_event_time_dt, last_event_time_dt = times

    run_times_string = Div(
        text=f"""
        <div style="
            background-color: #f0f8ff;
            border-radius: 10px;
            padding: 10px;
            width: fit-content;
            font-size: 14px;
        ">
            <p>Now displayed run: <strong>{runid}</strong></p>
            <p>Run start time: {run_start_time_dt}</p>
            <p>First event recorded at: {first_event_time_dt}</p>
            <p>Last event recorded at: {last_event_time_dt}</p>
        </div>
        """
    )

    # e6f7ff
    # Create a Div for displaying refresh status
    refresh_status = Div(
        text="""
        <div style="
            background-color: moccasin;
            border-radius: 10px;
            padding: 10px;
            width: fit-content;
            font-size: 14px;
            margin-left: 10px;
        ">
            <p>Runs last refreshed: never</p>
        </div>
        """
    )

    controls = row(run_select, run_times_string, refresh_status)

    # # TEST:
    # attr = 'value'
    # old = runid
    # new = runids[1]
    # update_camera_displays(attr, old, new)
    camera_displays = [
        (
            column(
                [
                    column(
                        displays[parentkey][childkey][4],
                        # header with title and description
                        displays[parentkey][childkey][1],  # RangeSlider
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

    # TODO: may want to add a list to the logging of all created tabs,
    # to keep track of what is being displayed
    request_processed = time.time() - requested_at_time
    logger.info(
        "Created layouts and TabPanel objects for tabs, "
        + f"for camera {camera_code} in {request_processed:.2f}s"
    )
    page_layout = column([controls, tabs], sizing_mode="scale_width")

    run_select.on_change("value", update)

    return page_layout, run_select, refresh_status


logger.info("Opening connection to ZODB")
db = DQMDB(read_only=True).root

available_cameras_in_db_keys = get_available_cameras_from_db_keys(db)
available_cameras_in_db = [
    f"NectarCAM {cam}" if cam != "QM" else "NectarCAM Qualification Model"
    for cam in available_cameras_in_db_keys
]
runs_for_available_cameras = {
    cam: get_run_ids_for_camera(db, cam) for cam in available_cameras_in_db_keys
}

page_layouts_per_camera = {}
run_selects_per_camera = {}
refresh_status_per_camera = {}
prev_run_counts = {}  # Cache for tracking previous run counts per camera
tab_panels_for_layout = []

for cam, runs in runs_for_available_cameras.items():
    logger.info(f"Camera {cam} has {len(runs)} runs in the database")
    page_layout, run_select, refresh_status = get_layout_per_camera(db, runs, cam)

    page_layouts_per_camera[cam] = page_layout
    run_selects_per_camera[cam] = run_select
    refresh_status_per_camera[cam] = refresh_status

    tab_panels_for_layout.append(TabPanel(child=page_layout, title=f"NectarCAM {cam}"))

run_explorer = MongoExplorer()
run_explorer.panel.title = "Run Config DB"
tab_panels_for_layout.append(run_explorer.panel)

tabs_for_layout = Tabs(tabs=tab_panels_for_layout, sizing_mode="scale_width")


def refresh_run_options_wrapper():
    """Wrapper for refresh_run_options that uses the global variables from main.py.

    This function is called periodically to update the available run list
    without refreshing the entire application, allowing users to see newly
    added runs without losing their current work.
    """
    start_time = time.time()
    try:
        refresh_run_options(
            db=db,
            available_cameras=available_cameras_in_db_keys,
            run_selects=run_selects_per_camera,
            refresh_statuses=refresh_status_per_camera,
            prev_run_counts=prev_run_counts,
        )
        logger.info(
            f"Refreshed run options for all cameras in {time.time() - start_time:.2f}s"
        )
    except Exception as e:
        logger.error(f"Failed to refresh run options: {e}")


# Add periodic callback to refresh run options every 5 minutes (300000 ms)
curdoc().add_periodic_callback(refresh_run_options_wrapper, 300000)

# Add to the Bokeh document
curdoc().add_root(tabs_for_layout)
curdoc().title = "NectarCAM Data Quality Monitoring web app"
