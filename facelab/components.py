import streamlit as st


def show_metric_card(name, value, image, score=None):
    with st.container(border=True):

        st.markdown(f"**{name}**")

        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.image(
                image,
                use_container_width=True
            )

        with col2:
            st.metric(
                "Фактическое значение",
                f"{value:.4f}"
            )

            if score is not None:
                if score >= 8:
                    color = "green"
                    status = "Высокое соответствие"

                elif score >= 5:
                    color = "orange"
                    status = "Среднее соответствие"

                else:
                    color = "red"
                    status = "Низкое соответствие"

                st.markdown(
                    f":{color}[**{score:.1f} / 10**]"
                )

                st.caption(status)

            else:
                st.caption(
                    "Геометрическое измерение. "
                    "Универсальная оценочная норма не задана."
                )