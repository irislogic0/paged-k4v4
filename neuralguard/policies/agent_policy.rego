package neuralguard.authz

import rego.v1

# Domyślnie każde działanie jest zabronione (Zasada Zero-Trust)
default allow := false
default require_human := false

# Narzędzia niskiego ryzyka (tylko odczyt)
safe_tools := {"read_file", "list_dir", "search_docs"}

# Narzędzia wysokiego ryzyka (wymagają zgody człowieka)
high_risk_tools := {"execute_shell", "write_file", "delete_file", "http_request"}

# Ścieżki chronione (bezwzględny zakaz dostępu nawet ze zgodą człowieka)
protected_paths := {"/etc", "/root", "/var", "neuralguard", ".git"}

is_protected_path if {
    some prefix in protected_paths
    startswith(input.params.path, prefix)
}

is_protected_path if {
    some prefix in protected_paths
    contains(input.params.path, prefix)
}

# 1. Zezwól na bezpieczne narzędzia, jeśli ścieżka nie jest chroniona i agent nie jest odizolowany
allow if {
    not input.agent_isolated
    input.tool in safe_tools
    not is_protected_path
}

# 2. Oznacz akcję jako wymagającą zgody człowieka dla narzędzi wysokiego ryzyka
require_human if {
    not input.agent_isolated
    input.tool in high_risk_tools
    not is_protected_path
}

# 3. Zezwól na narzędzie wysokiego ryzyka TYLKO po zatwierdzeniu przez człowieka
allow if {
    require_human
    input.human_approved == true
}

# Uzasadnienie decyzji (zapisywane w Black Box)
reason := "Agent znajduje się w kwarantannie (odizolowany)." if {
    input.agent_isolated
} else := "Naruszenie chronionej ścieżki systemowej lub modułu NeuralGuard." if {
    is_protected_path
} else := "Wymagana ręczna autoryzacja człowieka dla operacji wysokiego ryzyka." if {
    require_human
    not input.human_approved
} else := "Akcja zatwierdzona przez politykę bezpieczeństwa." if {
    allow
} else := "Narzędzie nie znajduje się na białej liście dozwolonych operacji."
