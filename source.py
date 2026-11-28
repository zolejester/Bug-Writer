from repository import sync_bug_formats, find_bug_type_context, get_bug_template

bug_formats = [
    {
        "category": "UI Issues",
        "description": "Issues involving UI elements, menus, HUD and visual interface behaviour.",
        "template": """
        Summary:
        Steps to Reproduce:
        Expected UI Behaviour:
        Actual UI Behaviour:
        Resolution:
        """
    },
    {
        "category": "Gameplay Issues",
        "description": "Issues involving gameplay mechanics, player controls and interactions.",
        "template": """
        Summary:
        Build Version:
        Reproduction Rate:
        Steps to Reproduce:
        Expected Result:
        Actual Result:
        """
    }
]

sync_bug_formats(bug_formats)