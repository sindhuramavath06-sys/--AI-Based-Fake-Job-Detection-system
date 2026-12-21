
import streamlit as st
from database import register_user, login_user


def authentication():

    st.title("🔐 AI Fake Job Detection System")

    st.write("Login or create an account to continue.")

    login_tab, register_tab = st.tabs(
        ["Login", "Register"]
    )

    # LOGIN SECTION
    with login_tab:

        st.subheader("Welcome Back")

        username = st.text_input(
            "Username",
            key="login_username"
        )

        password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )

        if st.button("Login", key="login_button"):

            if username.strip() and password:

                user = login_user(username, password)

                if user:

                    st.session_state["logged_in"] = True
                    st.session_state["user_id"] = user[0]
                    st.session_state["username"] = user[1]

                    st.success("Login successful!")

                    st.rerun()

                else:

                    st.error("Invalid username or password.")

            else:

                st.warning("Please enter username and password.")

    # REGISTRATION SECTION
    with register_tab:

        st.subheader("Create New Account")

        new_username = st.text_input(
            "Choose Username",
            key="register_username"
        )

        email = st.text_input(
            "Email Address",
            key="register_email"
        )

        new_password = st.text_input(
            "Create Password",
            type="password",
            key="register_password"
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password",
            key="confirm_password"
        )

        if st.button("Register", key="register_button"):

            if not all([
                new_username.strip(),
                email.strip(),
                new_password,
                confirm_password
            ]):

                st.warning("Please fill in all fields.")

            elif "@" not in email or "." not in email:

                st.warning("Please enter a valid email address.")

            elif new_password != confirm_password:

                st.error("Passwords do not match.")

            elif len(new_password) < 8:

                st.warning("Password must contain at least 8 characters.")

            else:

                success = register_user(
                    new_username.strip(),
                    email.strip(),
                    new_password
                )

                if success:

                    st.success(
                        "Account created successfully! Please log in."
                    )

                else:

                    st.error(
                        "Username or email already exists."
                    )
