import pandas as pd
import streamlit as st
from mysql.connector import Error as MySQLError

import database
import vision
from app_services import initialize_database
from frontend import render_metric_row, render_page_intro, render_section_heading

DRAFT_KEY = "meal_draft"
NUMBER_COLUMNS = ["weight_g", "calories", "protein", "carbs", "fat"]

initialize_database()
user_id = st.session_state.get("user_id")
if user_id is None:
    st.error("Please sign in to log a meal.")
    st.stop()

render_page_intro(
    "Meal analysis",
    "Log a meal from a photo",
    "Upload a clear photo of your plate. Nutrify will identify foods, estimate portions, and calculate macros.",
    icon=":material/add_a_photo:",
    image="meal",
)

saved_message = st.session_state.pop("meal_saved_message", None)
if saved_message:
    st.success(saved_message, icon=":material/check_circle:")
    st.balloons()

upload_panel, guide_panel = st.columns([3, 2], vertical_alignment="top")
with upload_panel:
    with st.container(border=True):
        render_section_heading(
            "Upload a photo",
            "JPG and PNG files are supported.",
            icon=":material/photo_camera:",
        )
        uploaded_file = st.file_uploader(
            "Choose a meal image",
            type=["jpg", "jpeg", "png"],
            help="JPG and PNG files are supported.",
        )
        if uploaded_file is not None:
            st.image(uploaded_file, caption="Image ready for analysis", width="stretch")

draft = st.session_state.get(DRAFT_KEY)
if uploaded_file is None or (draft and draft["file_id"] != uploaded_file.file_id):
    st.session_state.pop(DRAFT_KEY, None)
    draft = None

with guide_panel:
    with st.container(border=True):
        if uploaded_file is None:
            render_section_heading(
                "Tips for a good estimate",
                icon=":material/lightbulb:",
            )
            st.markdown(
                "- Shoot from above with the whole plate in frame.\n"
                "- Use good light and avoid heavy shadows.\n"
                "- Keep separate foods visibly apart where possible."
            )
            st.caption("You can review and correct the detected items before saving them.")
            analyze_submitted = False
        else:
            render_section_heading(
                "Ready to analyze",
                "Nutrify will identify foods, estimate portions, and calculate macros from this photo.",
                icon=":material/biotech:",
            )
            analyze_submitted = st.button(
                "Analyze meal photo" if draft is None else "Analyze again",
                type="primary" if draft is None else "secondary",
                icon=":material/document_scanner:",
                width="stretch",
            )

if uploaded_file is not None and analyze_submitted:
    with st.spinner("Vision AI is analyzing your food..."):
        try:
            analysis = vision.analyze_meal_bytes(uploaded_file.getvalue(), uploaded_file.type)
        except vision.MealAnalysisError as error:
            st.error(f"Could not analyze this photo. {error}", icon=":material/error:")
        else:
            draft = {
                "file_id": uploaded_file.file_id,
                "items": [
                    {
                        "food_name": item.food_name,
                        "pieces": item.pieces,
                        "weight_g": item.weight_g,
                        "calories": item.calories,
                        "protein": item.protein,
                        "carbs": item.carbs,
                        "fat": item.fat,
                    }
                    for item in analysis.items
                ],
            }
            st.session_state[DRAFT_KEY] = draft


def clean_rows(table):
    """Return (rows ready to save, problem message or None) from the edited table."""
    rows = []
    for record in table.to_dict("records"):
        name = str(record.get("food_name") or "").strip()
        values = [record.get(column) for column in NUMBER_COLUMNS]
        if not name and all(pd.isna(value) for value in values):
            continue
        if not name:
            return [], "Every item needs a food name."
        if any(pd.isna(value) or float(value) < 0 for value in values):
            return [], f"'{name}' needs a weight, calories and macros of zero or more."
        rows.append({"food_name": name[:255], **{c: float(record[c]) for c in NUMBER_COLUMNS}})
    if not rows:
        return [], "Add at least one food item before saving."
    return rows, None


if draft is not None:
    st.success("Analysis complete. Review the items, then save them.", icon=":material/check_circle:")
    with st.container(border=True):
        render_section_heading(
            "Detected items",
            "Estimates from the photo. Fix names or amounts, add or delete rows, then save.",
            icon=":material/restaurant:",
        )
        edited = st.data_editor(
            pd.DataFrame(draft["items"], columns=["food_name", "pieces", *NUMBER_COLUMNS]),
            key=f"meal_editor_{draft['file_id']}",
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            column_config={
                "food_name": st.column_config.TextColumn("Food", required=True, max_chars=255),
                "pieces": st.column_config.NumberColumn("Pieces", min_value=0, step=1, format="%d"),
                "weight_g": st.column_config.NumberColumn("Weight (g)", min_value=0, format="%.0f"),
                "calories": st.column_config.NumberColumn("Calories (kcal)", min_value=0, format="%.0f"),
                "protein": st.column_config.NumberColumn("Protein (g)", min_value=0, format="%.1f"),
                "carbs": st.column_config.NumberColumn("Carbs (g)", min_value=0, format="%.1f"),
                "fat": st.column_config.NumberColumn("Fat (g)", min_value=0, format="%.1f"),
            },
        )

        totals = edited[NUMBER_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0).sum()
        render_section_heading("Meal total", icon=":material/receipt_long:")
        render_metric_row(
            [
                ("Calories", f"{totals['calories']:.0f} kcal"),
                ("Protein", f"{totals['protein']:.1f} g"),
                ("Carbs", f"{totals['carbs']:.1f} g"),
                ("Fat", f"{totals['fat']:.1f} g"),
            ]
        )

        with st.container(horizontal=True, gap="small"):
            save_clicked = st.button(
                "Save to meal history", type="primary", icon=":material/save:"
            )
            discard_clicked = st.button("Discard", icon=":material/close:")

    if discard_clicked:
        st.session_state.pop(DRAFT_KEY, None)
        st.rerun()

    if save_clicked:
        rows, problem = clean_rows(edited)
        if problem:
            st.error(problem, icon=":material/error:")
        else:
            try:
                database.log_meals(user_id, rows)
            except MySQLError as error:
                st.error(f"Unable to save this meal to MySQL: {error}")
            else:
                st.session_state.pop(DRAFT_KEY, None)
                st.session_state["meal_saved_message"] = (
                    f"Saved {len(rows)} item{'s' if len(rows) != 1 else ''} to your meal history."
                )
                st.rerun()
