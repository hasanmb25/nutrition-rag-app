import altair as alt
import streamlit as st
from mysql.connector import Error as MySQLError

import database
import rag_chain
from ai_models import describe_ai_error, provider_label
from app_services import initialize_database
from frontend import (
    render_ai_answer,
    render_empty_state,
    render_metric_row,
    render_page_intro,
    render_section_heading,
)
from nutrition_estimates import (
    NutritionAssessmentError,
    assessment_with_explanation,
    generate_assessment,
    normalize_assessment,
)

initialize_database()
user_id = st.session_state.get("user_id")
if user_id is None:
    st.error("Please sign in to view your nutrition dashboard.")
    st.stop()

try:
    profile = database.get_user_by_id(user_id)
    if profile is None:
        st.error("The signed-in profile could not be found. Please sign in again.")
        st.stop()
    if not profile["openai_profile_consent"]:
        st.error(f"{provider_label()} processing consent is required for your profile estimates.")
        st.stop()
    assessment = database.get_profile_assessment(user_id)
except MySQLError as error:
    st.error(f"Unable to load your profile assessment: {error}")
    st.stop()

assessment_save_warning = None
assessment_model_warning = None
if assessment is None:
    try:
        assessment = generate_assessment(profile)
    except NutritionAssessmentError as error:
        assessment = assessment_with_explanation(
            profile,
            "These formula-based estimates are approximate and are not medical advice.",
        )
        assessment_model_warning = (
            f"{error} Formula-based estimates are shown; the AI explanation is unavailable."
        )
else:
    assessment = normalize_assessment(profile, assessment)

try:
    database.save_profile_assessment(user_id, assessment)
except MySQLError as error:
    assessment_save_warning = (
        "Your estimate is available for this visit, but could not be saved. "
        f"Details: {error}"
    )

render_page_intro(
    "Today's snapshot",
    f"Nutrition dashboard for {profile['username']}",
    "Formula-based and AI-explained wellness estimates, not medical advice or a diagnosis.",
    icon=":material/monitoring:",
    image="dashboard",
)
if assessment_save_warning:
    st.warning(assessment_save_warning, icon=":material/warning:")
if assessment_model_warning:
    st.warning(assessment_model_warning, icon=":material/warning:")

try:
    totals = database.get_today_totals(user_id)
except MySQLError as error:
    st.error(f"Unable to load today's nutrition totals: {error}")
    st.stop()

with st.container(horizontal=True, vertical_alignment="center", gap="small"):
    st.metric(
        "Calories today",
        f"{totals['calories']} kcal",
        icon=":material/local_fire_department:",
        help=f"Daily target: {assessment['daily_calorie_limit_kcal']} kcal",
        border=True,
    )
    st.metric("Protein", f"{totals['protein']} g", icon=":material/egg:", border=True)
    st.metric("Carbs", f"{totals['carbs']} g", icon=":material/bakery_dining:", border=True)
    st.metric("Fat", f"{totals['fat']} g", icon=":material/water_drop:", border=True)
    st.metric(
        "Daily target",
        f"{assessment['daily_calorie_limit_kcal']} kcal",
        icon=":material/flag:",
        border=True,
    )

calorie_target = float(assessment["daily_calorie_limit_kcal"] or 0)
calories_eaten = float(totals["calories"] or 0)
target_share = calories_eaten / calorie_target if calorie_target else 0.0
if target_share > 1:
    progress_text = (
        f":material/local_fire_department: {calories_eaten:.0f} of {calorie_target:.0f} kcal "
        f"eaten today, :orange[{calories_eaten - calorie_target:.0f} kcal over your target]"
    )
else:
    progress_text = (
        f":material/local_fire_department: {calories_eaten:.0f} of {calorie_target:.0f} kcal "
        f"eaten today, :green[{calorie_target - calories_eaten:.0f} kcal left]"
    )
st.progress(min(target_share, 1.0), text=progress_text)

today_tab, profile_tab, history_tab = st.tabs(
    [
        ":material/today: Today",
        ":material/person: Profile estimates",
        ":material/history: History",
    ]
)

with today_tab:
    daily_chart, critique_panel = st.columns([3, 2], vertical_alignment="top")
    with daily_chart:
        with st.container(border=True):
            render_section_heading(
                "Macronutrient balance",
                "Grams of protein, carbohydrates and fat logged today.",
                icon=":material/bar_chart:",
            )
            macro_grams = [
                {"Macronutrient": "Protein", "Grams": float(totals["protein"] or 0), "kcal per g": 4},
                {"Macronutrient": "Carbs", "Grams": float(totals["carbs"] or 0), "kcal per g": 4},
                {"Macronutrient": "Fat", "Grams": float(totals["fat"] or 0), "kcal per g": 9},
            ]
            for row in macro_grams:
                row["Calories"] = row["Grams"] * row["kcal per g"]

            if not any(row["Grams"] for row in macro_grams):
                render_empty_state(
                    "Nothing logged yet today. Log a meal to see your macro balance."
                )
            else:
                macro_order = ["Protein", "Carbs", "Fat"]

                def macro_color(legend=None):
                    return alt.Color(
                        "Macronutrient:N",
                        sort=macro_order,
                        scale=alt.Scale(domain=macro_order),
                        legend=legend,
                    )

                macro_data = alt.Data(values=macro_grams)
                bar_column, donut_column = st.columns([3, 2], vertical_alignment="center")
                with bar_column:
                    st.altair_chart(
                        alt.Chart(macro_data)
                        .mark_bar(cornerRadiusEnd=6)
                        .encode(
                            x=alt.X("Grams:Q", title="Grams logged today"),
                            y=alt.Y("Macronutrient:N", sort=macro_order, title=None),
                            color=macro_color(),
                            tooltip=[
                                alt.Tooltip("Macronutrient:N"),
                                alt.Tooltip("Grams:Q", format=".1f", title="g"),
                            ],
                        )
                        .properties(height=220),
                    )
                with donut_column:
                    st.caption("Share of calories", text_alignment="center")
                    st.altair_chart(
                        alt.Chart(macro_data)
                        .mark_arc(innerRadius=50, cornerRadius=4, padAngle=0.02)
                        .encode(
                            theta=alt.Theta("Calories:Q", stack=True),
                            color=macro_color(
                                alt.Legend(orient="bottom", title=None, direction="horizontal")
                            ),
                            tooltip=[
                                alt.Tooltip("Macronutrient:N"),
                                alt.Tooltip("Calories:Q", format=".0f", title="kcal"),
                            ],
                        )
                        .properties(height=220),
                    )
    with critique_panel:
        with st.container(border=True):
            render_section_heading(
                "Nutrition critique",
                "AI feedback on today's intake. Informational only; it does not replace professional advice.",
                icon=":material/clinical_notes:",
            )
            generate_report = st.button(
                "Synthesize nutrition report",
                type="primary",
                icon=":material/auto_awesome:",
                width="stretch",
            )
    if generate_report:
        with st.spinner("Generating your report..."):
            critique_chain = rag_chain.get_clinical_critique_chain()
            try:
                report = critique_chain.invoke(
                    {
                        "calories": totals["calories"],
                        "protein": totals["protein"],
                        "carbs": totals["carbs"],
                        "fat": totals["fat"],
                        "daily_calorie_target": assessment["daily_calorie_limit_kcal"],
                        "goal": assessment["goal"],
                    }
                )
            except Exception as error:
                print(f"Nutrition report failed: {error!r}")
                report = None
                st.error(
                    f"Could not generate the nutrition report. {describe_ai_error(error)}",
                    icon=":material/error:",
                )
    if generate_report and report is not None:
        with st.container(border=True):
            render_ai_answer(
                report,
                caption=f"Based on today's logged intake and your {assessment['goal'].lower()} goal.",
            )

with profile_tab:
    render_section_heading(
        "Profile estimates",
        "BMI reference ranges and calorie needs are approximate.",
        icon=":material/person:",
    )
    render_metric_row(
        [
            ("Current weight", f"{float(profile['weight_kg']):.1f} kg"),
            ("BMI", f"{assessment['bmi']:.1f}"),
            ("BMR estimate", f"{assessment['bmr_kcal']:.0f} kcal/day"),
            (
                "Target weight range",
                f"{assessment['target_weight_min_kg']:.1f}-"
                f"{assessment['target_weight_max_kg']:.1f} kg",
            ),
            ("Suggested goal", assessment["goal"]),
            ("Daily calorie target", f"{assessment['daily_calorie_limit_kcal']} kcal/day"),
        ]
    )
    if profile.get("sex_for_bmr") not in ("male", "female"):
        st.caption(
            "Because no optional BMR sex input was provided, BMR and calorie target "
            "use a rough midpoint of the two standard Mifflin-St Jeor estimates."
        )
    with st.container(border=True):
        render_ai_answer(assessment["explanation"])

with history_tab:
    render_section_heading(
        "Recent daily history",
        "Review your logged meals alongside the calorie trend.",
        icon=":material/history:",
    )
    try:
        history = database.get_daily_history(user_id)
    except MySQLError as error:
        st.error(f"Unable to load your meal history: {error}")
    else:
        if history:
            history_columns, chart_columns = st.columns([3, 2], vertical_alignment="top")
            with history_columns:
                with st.container(border=True):
                    st.dataframe(history, hide_index=True, width="stretch")
            with chart_columns:
                with st.container(border=True):
                    st.caption("Calorie trend")
                    st.line_chart(
                        sorted(history, key=lambda entry: entry["log_date"]),
                        x="log_date",
                        y="calories",
                        x_label="Date",
                        y_label="Calories",
                    )
        else:
            render_empty_state("Your meals will appear here after you log them.")
