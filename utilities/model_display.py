"""Labels and equations for registered models and ordered Approach 2 pairs."""

import ast
import hashlib
import inspect
import re

from ivivc_core.selections import Approach2ModelPair


def describe_model_selection(model_key, models_registry):
    """Describe a result without treating a model pair as a registry entry.

    This is a presentation helper, not selection validation. Unknown or malformed
    keys can therefore still label an error result. Identical pairs retain the
    historical label and DOM fragment; mixed pairs use an injective encoding of
    the ordered token, in a separate namespace from the legacy model fragments.
    """
    approach_id, separator, token = model_key.partition(':')
    token = token if separator else approach_id

    def component(model_name):
        spec = models_registry.get(model_name, {})
        equation = spec.get('latex_equation')
        if not equation and spec.get('model_function') is not None:
            equation = get_human_readable_function(spec['model_function'])
        return {
            'model_name': model_name,
            'label': spec.get('display_name', model_name),
            'equation': equation or '',
        }

    pair = None
    if approach_id == 'approach2' and separator:
        names = token.split('|')
        try:
            if len(names) == 1:
                pair = Approach2ModelPair(names[0], names[0])
            elif len(names) == 2:
                pair = Approach2ModelPair(*names)
        except (TypeError, ValueError):
            pass  # Keep the original key available to label its error result.

    in_vitro = component(pair.in_vitro_model) if pair else None
    in_vivo = component(pair.in_vivo_model) if pair else None
    is_mixed = pair is not None and not pair.is_same_model
    if pair:
        model_key = pair.key
        token = model_key.partition(':')[2]
    common = in_vitro if pair else component(token)
    label = (f"In vitro: {in_vitro['label']} · In vivo: {in_vivo['label']}"
             if is_mixed else common['label'])
    if is_mixed:
        dom_id = 'pair_' + token.encode('utf-8').hex()
    elif re.fullmatch(r'[A-Za-z0-9_]+', token):
        dom_id = token.replace('_', '-')
    else:
        dom_id = 'model_' + token.encode('utf-8').hex()
    return {
        'key': model_key,
        'approach_id': approach_id,
        'token': token,
        'label': label,
        'dom_id': dom_id,
        'is_mixed': is_mixed,
        'model_name': None if is_mixed or not separator else token,
        'equation': None if is_mixed else common['equation'],
        'in_vitro': in_vitro,
        'in_vivo': in_vivo,
    }


def model_pair_export_filename(model_key, output):
    """Return a compact mixed-pair basename that survives export truncation.

    Full model labels remain in captions and report content. The short digest
    binds both ordered model identifiers and the exact output/method, including
    any parts omitted from the readable abbreviations. Legacy names are left to
    the existing exporters by returning ``None`` for an identical-model pair.
    """
    display = describe_model_selection(model_key, {})
    if not display['is_mixed']:
        return None
    output = str(output or 'result')

    def abbreviated(value, limit):
        return re.sub(r'[^a-z0-9]+', '-', value.lower()).strip('-')[:limit].rstrip('-') or 'result'

    digest = hashlib.sha256((display['key'] + '\0' + output).encode('utf-8')).hexdigest()[:16]
    return (f"a2-{abbreviated(output, 18)}"
            f"-vitro-{abbreviated(display['in_vitro']['model_name'], 12)}"
            f"-vivo-{abbreviated(display['in_vivo']['model_name'], 12)}-{digest}")


def func_to_latex(func):
    """
    Convert a Python function to a LaTeX string.
    
    Args:
    func (callable): The function to convert
    
    Returns:
    str: A LaTeX formatted string representing the function
    """
    # Get the source code of the function
    source = inspect.getsource(func)
    # remove numpy calls
    source = source.replace('np.','')
    
    # Parse the source code into an AST
    tree = ast.parse(source)
    
    # Find the return statement
    return_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Return):
            return_node = node
            break
    
    if return_node is None:
        return "Could not parse function"
    
    # Convert the AST to LaTeX
    latex = ast_to_latex(return_node.value)
    
    return f"y = {latex}"

def ast_to_latex(node):
    """
    Recursively convert an AST node to LaTeX.
    """
    if isinstance(node, ast.BinOp):
        left = ast_to_latex(node.left)
        right = ast_to_latex(node.right)
        if isinstance(node.op, ast.Add):
            return f"{left} + {right}"
        elif isinstance(node.op, ast.Sub):
            return f"{left} - {right}"
        elif isinstance(node.op, ast.Mult):
            return f"{left} \\cdot {right}"
        elif isinstance(node.op, ast.Div):
            return f"\\frac{{{left}}}{{{right}}}"
        elif isinstance(node.op, ast.Pow):
            return f"{left}^{{{right}}}"
    if isinstance(node, ast.UnaryOp):
        operand = ast_to_latex(node.operand)
        if isinstance(node.op, ast.USub):
            return f"- {operand}"
        elif isinstance(node.op, ast.UAdd):
            return f"+ {operand}"
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            if node.func.id in ['exp']:
                return f"e^{{{ast_to_latex(node.args[0])}}}"
            elif node.func.id in ['sin', 'cos', 'tan', 'log', 'sqrt']:
                return f"\\{node.func.id}({ast_to_latex(node.args[0])})"
            elif node.func.id in ['sign', 'abs']:
                return '\\mathrm{'+ f"{node.func.id}"+'}'+f"({ast_to_latex(node.args[0])})"
    elif isinstance(node, ast.Name):
        return node.id
    elif isinstance(node, ast.Num):
        return str(node.n)
    return str(node)

def get_human_readable_function(model_function, params=None):
    """
    Generate a human-readable LaTeX string for the model function.
    
    Args:
    model_function (callable): The model function
    params (dict): A dictionary of parameter names and values
    
    Returns:
    str: A LaTeX formatted string representing the model function
    """
    latex_func = func_to_latex(model_function)
    
    # Replace parameter names with their values
    if params is not None:
        for param, value in params.items():
            latex_func = latex_func.replace(param, f"{value:.2f}")
    
    return latex_func

