from dataclasses import dataclass, field
from typing import List, Dict, Set, Optional, Any, Tuple
from pathlib import Path

try:
    from .ast_nodes import (
        ASTNode, NumberNode, StringNode, BooleanNode, NilNode,
        VariableNode, BinaryOpNode, UnaryOpNode, AssignmentNode,
        VarDeclarationNode, BlockNode, IfNode, WhileNode,
        FunctionDefNode, CallNode, ReturnNode, PrintNode,
        ExpressionStmtNode, ProgramNode, ASTVisitor,
        ListNode, DictNode, IndexNode, IndexAssignmentNode,
        ClassDefNode, GetPropertyNode, SetPropertyNode, ThisNode, SuperPropertyNode,
        DebuggerNode, TryCatchNode, ThrowNode, BreakNode, ContinueNode, LambdaNode,
        ImportNode
    )
    from .parser import load_module_ast
except ImportError:
    from ast_nodes import (
        ASTNode, NumberNode, StringNode, BooleanNode, NilNode,
        VariableNode, BinaryOpNode, UnaryOpNode, AssignmentNode,
        VarDeclarationNode, BlockNode, IfNode, WhileNode,
        FunctionDefNode, CallNode, ReturnNode, PrintNode,
        ExpressionStmtNode, ProgramNode, ASTVisitor,
        ListNode, DictNode, IndexNode, IndexAssignmentNode,
        ClassDefNode, GetPropertyNode, SetPropertyNode, ThisNode, SuperPropertyNode,
        DebuggerNode, TryCatchNode, ThrowNode, BreakNode, ContinueNode, LambdaNode,
        ImportNode
    )
    from parser import load_module_ast


BUILTIN_NAMES: Set[str] = {
    "len", "append", "pop", "keys", "values",
    "str", "int", "float", "type", "clock",
    "abs", "sqrt", "min", "max",
    "read_file", "write_file", "remove_file",
    "map", "filter", "reduce",
    "gc", "gc_stats",
}

BUILTIN_CONSTS: Dict[str, str] = {
    "PI": "val_number(3.14159265358979323846)",
    "E": "val_number(2.71828182845904523536)",
}


def escape_c_string(s: str) -> str:
    escaped = []
    for ch in s:
        if ch == '\\':
            escaped.append('\\\\')
        elif ch == '"':
            escaped.append('\\"')
        elif ch == '\n':
            escaped.append('\\n')
        elif ch == '\t':
            escaped.append('\\t')
        elif ch == '\r':
            escaped.append('\\r')
        else:
            escaped.append(ch)
    return "".join(escaped)


@dataclass
class VarBinding:
    uid: int
    name: str
    is_global: bool = False
    is_captured: bool = False
    is_param: bool = False
    is_this: bool = False
    scope_id: int = 0

    @property
    def c_val_name(self) -> str:
        if self.is_global:
            return f"_v_{self.name}"
        if self.is_this:
            return "this"
        return f"_l_{self.name}_{self.uid}"

    @property
    def c_uv_name(self) -> str:
        return f"_uv_{self.name}_{self.uid}"


@dataclass
class UpvalueSpec:
    index: int
    is_local: bool
    target_uid: int
    source_binding: Optional[VarBinding] = None
    parent_upvalue_idx: int = -1


@dataclass
class FunctionScope:
    scope_id: int
    kind: str  # "script", "function", "method", "closure"
    name: str
    c_name: str
    parent: Optional['FunctionScope'] = None
    class_name: Optional[str] = None
    block_stack: List[Dict[str, VarBinding]] = field(default_factory=list)
    upvalues: List[UpvalueSpec] = field(default_factory=list)
    upvalue_map: Dict[int, int] = field(default_factory=dict)  # target_uid -> upvalue index
    param_bindings: List[VarBinding] = field(default_factory=list)
    this_binding: Optional[VarBinding] = None


class ScopeAnalyzer:
    """Lexical scope and upvalue analyzer for C closure conversion."""

    def __init__(self):
        self._uid_counter = 0
        self._scope_counter = 0
        self._closure_counter = 0

        self.global_vars: Set[str] = set()
        self.top_functions: Dict[str, FunctionDefNode] = {}
        self.classes: Dict[str, ClassDefNode] = {}

        # Resolution tables keyed by id(node)
        self.decl_bindings: Dict[int, VarBinding] = {}
        self.ref_resolutions: Dict[int, Tuple[str, Any]] = {}
        self.fn_scopes: Dict[int, FunctionScope] = {}
        self.block_fn_predecls: Dict[int, List[Tuple[FunctionDefNode, VarBinding]]] = {}

        self.script_scope = self._new_scope("script", "main", "main", parent=None)
        self.current_scope = self.script_scope

    def _next_uid(self) -> int:
        self._uid_counter += 1
        return self._uid_counter

    def _new_scope(
        self,
        kind: str,
        name: str,
        c_name: str,
        parent: Optional[FunctionScope],
        class_name: Optional[str] = None
    ) -> FunctionScope:
        self._scope_counter += 1
        return FunctionScope(
            scope_id=self._scope_counter,
            kind=kind,
            name=name,
            c_name=c_name,
            parent=parent,
            class_name=class_name if class_name is not None else (parent.class_name if parent else None),
        )

    def _declare_local(self, name: str, is_param: bool = False, is_this: bool = False) -> VarBinding:
        binding = VarBinding(
            uid=self._next_uid(),
            name=name,
            is_global=False,
            is_captured=False,
            is_param=is_param,
            is_this=is_this,
            scope_id=self.current_scope.scope_id,
        )
        self.current_scope.block_stack[-1][name] = binding
        return binding

    def _add_upvalue(
        self,
        scope: FunctionScope,
        target_uid: int,
        is_local: bool,
        source_binding: Optional[VarBinding] = None,
        parent_upvalue_idx: int = -1
    ) -> int:
        if target_uid in scope.upvalue_map:
            return scope.upvalue_map[target_uid]
        idx = len(scope.upvalues)
        scope.upvalues.append(UpvalueSpec(
            index=idx,
            is_local=is_local,
            target_uid=target_uid,
            source_binding=source_binding,
            parent_upvalue_idx=parent_upvalue_idx,
        ))
        scope.upvalue_map[target_uid] = idx
        return idx

    def _resolve_in_scope(self, scope: FunctionScope, name: str, for_assign: bool = False) -> Tuple[str, Any]:
        # 1. Search local blocks of this function scope (innermost first)
        for block in reversed(scope.block_stack):
            if name in block:
                return ("local", block[name])

        # 2. Search enclosing scopes for upvalues
        if scope.parent is not None:
            parent_res = self._resolve_in_scope(scope.parent, name, for_assign=for_assign)
            if parent_res[0] == "local":
                target: VarBinding = parent_res[1]
                target.is_captured = True
                uv_idx = self._add_upvalue(scope, target.uid, is_local=True, source_binding=target)
                return ("upvalue", uv_idx)
            if parent_res[0] == "upvalue":
                parent_uv_idx: int = parent_res[1]
                target_uid = scope.parent.upvalues[parent_uv_idx].target_uid
                uv_idx = self._add_upvalue(scope, target_uid, is_local=False, parent_upvalue_idx=parent_uv_idx)
                return ("upvalue", uv_idx)
            return parent_res

        # 3. Script / global scope lookup
        if name in self.global_vars:
            return ("global_var", name)
        if name in self.top_functions and not for_assign:
            return ("global_fn", name)
        if name in self.classes and not for_assign:
            return ("global_class", name)
        if name in BUILTIN_NAMES and not for_assign:
            return ("builtin", name)
        if name in BUILTIN_CONSTS and not for_assign:
            return ("const", name)

        # Fallback: implicit global variable
        self.global_vars.add(name)
        return ("global_var", name)

    def analyze_program(self, statements: List[ASTNode]) -> None:
        # First pass: collect top-level classes, functions, and globals
        for stmt in statements:
            if isinstance(stmt, ClassDefNode):
                self.classes[stmt.name] = stmt
            elif isinstance(stmt, FunctionDefNode):
                self.top_functions[stmt.name] = stmt
            elif isinstance(stmt, VarDeclarationNode):
                self.global_vars.add(stmt.name)
            elif isinstance(stmt, AssignmentNode):
                self.global_vars.add(stmt.variable)

        # Analyze class methods
        for cname, cnode in self.classes.items():
            for method in cnode.methods:
                self._analyze_method(cname, method)

        # Analyze top-level functions
        for fname, fnode in self.top_functions.items():
            self._analyze_top_function(fnode)

        # Analyze top-level statements in script_scope
        for stmt in statements:
            if not isinstance(stmt, (ClassDefNode, FunctionDefNode)):
                self._visit(stmt)

    def _analyze_method(self, class_name: str, method: FunctionDefNode) -> None:
        scope = self._new_scope(
            kind="method",
            name=method.name,
            c_name=f"_method_{class_name}_{method.name}",
            parent=self.script_scope,
            class_name=class_name,
        )
        self.fn_scopes[id(method)] = scope
        prev = self.current_scope
        self.current_scope = scope
        scope.block_stack.append({})

        scope.this_binding = self._declare_local("this", is_param=True, is_this=True)
        for p in method.params:
            scope.param_bindings.append(self._declare_local(p, is_param=True))

        self._analyze_block_statements(id(method.body), method.body.statements)

        scope.block_stack.pop()
        self.current_scope = prev

    def _analyze_top_function(self, node: FunctionDefNode) -> None:
        scope = self._new_scope(
            kind="function",
            name=node.name,
            c_name=f"_fn_{node.name}",
            parent=self.script_scope,
        )
        self.fn_scopes[id(node)] = scope
        prev = self.current_scope
        self.current_scope = scope
        scope.block_stack.append({})

        for p in node.params:
            scope.param_bindings.append(self._declare_local(p, is_param=True))

        self._analyze_block_statements(id(node.body), node.body.statements)

        scope.block_stack.pop()
        self.current_scope = prev

    def _analyze_closure_body(self, node: ASTNode, name: str, params: List[str], body: BlockNode) -> FunctionScope:
        self._closure_counter += 1
        c_name = f"_cl_{self._closure_counter}"
        scope = self._new_scope(
            kind="closure",
            name=name,
            c_name=c_name,
            parent=self.current_scope,
        )
        self.fn_scopes[id(node)] = scope
        prev = self.current_scope
        self.current_scope = scope
        scope.block_stack.append({})

        for p in params:
            scope.param_bindings.append(self._declare_local(p, is_param=True))

        self._analyze_block_statements(id(body), body.statements)

        scope.block_stack.pop()
        self.current_scope = prev
        return scope

    def _analyze_block_statements(self, block_node_id: int, statements: List[ASTNode]) -> None:
        # Pre-declare nested FunctionDefNodes in this block so self & mutual recursion work
        predecls: List[Tuple[FunctionDefNode, VarBinding]] = []
        for stmt in statements:
            if isinstance(stmt, FunctionDefNode):
                binding = self._declare_local(stmt.name)
                self.decl_bindings[id(stmt)] = binding
                predecls.append((stmt, binding))
        if predecls:
            self.block_fn_predecls[block_node_id] = predecls

        for stmt in statements:
            self._visit(stmt)

    def _is_global_level(self) -> bool:
        return self.current_scope.kind == "script" and len(self.current_scope.block_stack) == 0

    def _visit(self, node: Optional[ASTNode]) -> None:
        if node is None:
            return
        if isinstance(node, BlockNode):
            self.current_scope.block_stack.append({})
            self._analyze_block_statements(id(node), node.statements)
            self.current_scope.block_stack.pop()
        elif isinstance(node, VarDeclarationNode):
            if node.initializer is not None:
                self._visit(node.initializer)
            if self._is_global_level():
                self.global_vars.add(node.name)
                self.decl_bindings[id(node)] = VarBinding(
                    uid=self._next_uid(),
                    name=node.name,
                    is_global=True,
                )
            else:
                binding = self._declare_local(node.name)
                self.decl_bindings[id(node)] = binding
        elif isinstance(node, FunctionDefNode):
            # Nested function inside a block/function/method/closure
            if id(node) not in self.decl_bindings:
                binding = self._declare_local(node.name)
                self.decl_bindings[id(node)] = binding
            self._analyze_closure_body(node, node.name, node.params, node.body)
        elif isinstance(node, LambdaNode):
            self._analyze_closure_body(node, "<lambda>", node.params, node.body)
        elif isinstance(node, VariableNode):
            self.ref_resolutions[id(node)] = self._resolve_in_scope(self.current_scope, node.name)
        elif isinstance(node, AssignmentNode):
            self._visit(node.value)
            self.ref_resolutions[id(node)] = self._resolve_in_scope(self.current_scope, node.variable, for_assign=True)
        elif isinstance(node, ThisNode):
            self.ref_resolutions[id(node)] = self._resolve_in_scope(self.current_scope, "this")
        elif isinstance(node, SuperPropertyNode):
            self.ref_resolutions[id(node)] = self._resolve_in_scope(self.current_scope, "this")
        elif isinstance(node, IfNode):
            self._visit(node.condition)
            self._visit(node.then_branch)
            self._visit(node.else_branch)
        elif isinstance(node, WhileNode):
            self._visit(node.condition)
            self._visit(node.body)
            self._visit(node.increment)
        elif isinstance(node, TryCatchNode):
            self.current_scope.block_stack.append({})
            self._analyze_block_statements(id(node.try_block), node.try_block.statements)
            self.current_scope.block_stack.pop()

            self.current_scope.block_stack.append({})
            if node.catch_var:
                binding = self._declare_local(node.catch_var)
                self.decl_bindings[id(node)] = binding
            self._analyze_block_statements(id(node.catch_block), node.catch_block.statements)
            self.current_scope.block_stack.pop()
        elif isinstance(node, ThrowNode):
            self._visit(node.expression)
        elif isinstance(node, ReturnNode):
            self._visit(node.value)
        elif isinstance(node, PrintNode):
            self._visit(node.expression)
        elif isinstance(node, ExpressionStmtNode):
            self._visit(node.expression)
        elif isinstance(node, BinaryOpNode):
            self._visit(node.left)
            self._visit(node.right)
        elif isinstance(node, UnaryOpNode):
            self._visit(node.operand)
        elif isinstance(node, CallNode):
            self._visit(node.callee)
            for arg in node.arguments:
                self._visit(arg)
        elif isinstance(node, ListNode):
            for elem in node.elements:
                self._visit(elem)
        elif isinstance(node, DictNode):
            for k, v in node.entries:
                self._visit(k)
                self._visit(v)
        elif isinstance(node, IndexNode):
            self._visit(node.target)
            self._visit(node.index)
        elif isinstance(node, IndexAssignmentNode):
            self._visit(node.target)
            self._visit(node.index)
            self._visit(node.value)
        elif isinstance(node, GetPropertyNode):
            self._visit(node.target)
        elif isinstance(node, SetPropertyNode):
            self._visit(node.target)
            self._visit(node.value)


class CTranspiler(ASTVisitor):
    def __init__(self, include_runtime: bool = True, base_dir: Optional[str] = None):
        self.include_runtime = include_runtime
        self.base_dir = base_dir
        self.imported_modules: Set[str] = set()
        self.indent_level = 0

        self.analyzer = ScopeAnalyzer()
        self.current_scope: Optional[FunctionScope] = None
        self.try_depth: int = 0
        self.loop_stack: List[Tuple[int, int]] = []  # (loop_id, loop_try_depth)
        self._block_id_counter = 0
        self._loop_id_counter = 0

        self.closure_decls: List[str] = []
        self.closure_defs: List[str] = []

    def _expand_imports(self, statements: List[ASTNode]) -> List[ASTNode]:
        expanded: List[ASTNode] = []
        for stmt in statements:
            if isinstance(stmt, ImportNode):
                canonical_path, mod_ast = load_module_ast(stmt.path, self.base_dir)
                if canonical_path in self.imported_modules:
                    continue
                self.imported_modules.add(canonical_path)
                prev_base = self.base_dir
                self.base_dir = str(Path(canonical_path).parent)
                try:
                    expanded.extend(self._expand_imports(mod_ast.statements))
                finally:
                    self.base_dir = prev_base
            else:
                expanded.append(stmt)
        return expanded

    def indent(self) -> str:
        return "    " * self.indent_level

    def c_ident(self, name: str) -> str:
        if name == "this":
            return "this"
        return f"_v_{name}"

    def c_fn_ident(self, name: str) -> str:
        return f"_fn_{name}"

    def _next_block_id(self) -> int:
        self._block_id_counter += 1
        return self._block_id_counter

    def _next_loop_id(self) -> int:
        self._loop_id_counter += 1
        return self._loop_id_counter

    def transpile_statement(self, stmt: ASTNode) -> str:
        code = self.visit(stmt)
        if code and not code.endswith(';') and not code.endswith('}'):
            code += ';'
        return code

    def _emit_stmt_list(self, block_node_id: int, statements: List[ASTNode], tm_var: str) -> List[str]:
        lines: List[str] = []

        # Pre-declare nested functions in this block for self & mutual recursion
        predecls = self.analyzer.block_fn_predecls.get(block_node_id, [])
        for _, binding in predecls:
            if binding.is_captured:
                lines.append(f"{self.indent()}ObjUpvalue* {binding.c_uv_name} = val_make_upvalue(val_nil());")
                lines.append(f"{self.indent()}gc_push_upval_root(&{binding.c_uv_name});")
                lines.append(f"{self.indent()}_gc_temp_top = {tm_var};")
            else:
                lines.append(f"{self.indent()}Value {binding.c_val_name} = val_nil();")
                lines.append(f"{self.indent()}gc_push_root(&{binding.c_val_name});")

        for stmt in statements:
            code = self.transpile_statement(stmt)
            if code:
                lines.append(f"{self.indent()}{code}")
                if not isinstance(stmt, (ReturnNode, BreakNode, ContinueNode, ClassDefNode)):
                    lines.append(f"{self.indent()}_gc_temp_top = {tm_var};")
        return lines

    def _emit_closure_creation(self, scope: FunctionScope) -> str:
        if not scope.upvalues:
            return f"val_make_closure({scope.c_name}, 0, NULL)"
        uv_exprs: List[str] = []
        for uv in scope.upvalues:
            if uv.is_local:
                assert uv.source_binding is not None
                uv_exprs.append(uv.source_binding.c_uv_name)
            else:
                uv_exprs.append(f"__env[{uv.parent_upvalue_idx}]")
        arr = f"(ObjUpvalue*[]){{ {', '.join(uv_exprs)} }}"
        return f"val_make_closure({scope.c_name}, {len(uv_exprs)}, {arr})"

    def _emit_closure_def(self, node: ASTNode, params: List[str], body: BlockNode) -> FunctionScope:
        scope = self.analyzer.fn_scopes[id(node)]
        self.closure_decls.append(f"static Value {scope.c_name}(ObjUpvalue** __env, int __argc, Value* __argv);")

        prev_indent = self.indent_level
        prev_scope = self.current_scope
        prev_try = self.try_depth
        prev_loops = self.loop_stack

        self.indent_level = 1
        self.current_scope = scope
        self.try_depth = 0
        self.loop_stack = []

        lines: List[str] = [f"static Value {scope.c_name}(ObjUpvalue** __env, int __argc, Value* __argv) {{"]
        lines.append(f"{self.indent()}(void)__env; (void)__argc; (void)__argv;")
        lines.append(f"{self.indent()}int _fn_rm = _gc_root_top;")
        lines.append(f"{self.indent()}int _fn_um = _gc_upval_root_top;")
        lines.append(f"{self.indent()}int _fn_tm = _gc_temp_top;")

        # Bind parameters and root them BEFORE any heap allocation (boxing)
        raw_param_names: List[str] = []
        for idx, binding in enumerate(scope.param_bindings):
            raw_name = f"_arg_{binding.uid}" if binding.is_captured else binding.c_val_name
            raw_param_names.append(raw_name)
            lines.append(f"{self.indent()}Value {raw_name} = ({idx} < __argc) ? __argv[{idx}] : val_nil();")
            lines.append(f"{self.indent()}gc_push_root(&{raw_name});")

        for binding, raw_name in zip(scope.param_bindings, raw_param_names):
            if binding.is_captured:
                lines.append(f"{self.indent()}ObjUpvalue* {binding.c_uv_name} = val_make_upvalue({raw_name});")
                lines.append(f"{self.indent()}gc_push_upval_root(&{binding.c_uv_name});")

        if scope.param_bindings:
            lines.append(f"{self.indent()}_gc_temp_top = _fn_tm;")

        lines.extend(self._emit_stmt_list(id(body), body.statements, "_fn_tm"))

        lines.append(f"{self.indent()}_gc_root_top = _fn_rm;")
        lines.append(f"{self.indent()}_gc_upval_root_top = _fn_um;")
        lines.append(f"{self.indent()}_gc_temp_top = _fn_tm;")
        lines.append(f"{self.indent()}return val_nil();")
        lines.append("}\n")

        self.indent_level = prev_indent
        self.current_scope = prev_scope
        self.try_depth = prev_try
        self.loop_stack = prev_loops

        self.closure_defs.append("\n".join(lines))
        return scope

    def transpile(self, node: ProgramNode) -> str:
        all_statements = self._expand_imports(node.statements)

        # Pass 1: lexical scope & closure upvalue analysis
        self.analyzer = ScopeAnalyzer()
        self.analyzer.analyze_program(all_statements)

        # Pass 2: code generation
        method_impls: List[str] = []
        for cname, cnode in self.analyzer.classes.items():
            for method in cnode.methods:
                method_impls.append(self.transpile_method(cname, method))

        fn_impls: List[str] = []
        for fname, fnode in self.analyzer.top_functions.items():
            fn_impls.append(self._transpile_top_function(fnode))

        # Main entrypoint
        self.current_scope = self.analyzer.script_scope
        self.try_depth = 0
        self.loop_stack = []

        main_lines: List[str] = []
        main_lines.append("int main(int argc, char** argv) {")
        self.indent_level = 1
        main_lines.append(f"{self.indent()}(void)argc; (void)argv;")
        main_lines.append("#ifdef BENCH_TIME")
        main_lines.append(f"{self.indent()}struct timespec _bench_t0, _bench_t1;")
        main_lines.append(f"{self.indent()}clock_gettime(CLOCK_MONOTONIC, &_bench_t0);")
        main_lines.append("#endif")
        main_lines.append(f"{self.indent()}int _main_tm = _gc_temp_top;")

        # Register globals as GC roots
        for gvar in sorted(self.analyzer.global_vars):
            main_lines.append(f"{self.indent()}{self.c_ident(gvar)} = val_nil();")
            main_lines.append(f"{self.indent()}gc_push_root(&{self.c_ident(gvar)});")

        # Register class roots before instantiation
        for cname in sorted(self.analyzer.classes.keys()):
            main_lines.append(f"{self.indent()}class_{cname} = NULL;")
            main_lines.append(f"{self.indent()}gc_register_class(&class_{cname});")

        # Class creation and method registration (preserve declaration order for inheritance)
        for cname, cnode in self.analyzer.classes.items():
            super_expr = f"class_{cnode.superclass}" if cnode.superclass else "NULL"
            main_lines.append(f"{self.indent()}class_{cname} = val_make_class(\"{cname}\", {super_expr}).as.klass;")
            main_lines.append(f"{self.indent()}_gc_temp_top = _main_tm;")
            for method in cnode.methods:
                main_lines.append(f"{self.indent()}val_class_add_method(class_{cname}, \"{method.name}\", _method_{cname}_{method.name});")

        main_lines.append("")

        # Top-level statements
        for stmt in all_statements:
            if not isinstance(stmt, (ClassDefNode, FunctionDefNode)):
                code = self.transpile_statement(stmt)
                if code:
                    main_lines.append(f"{self.indent()}{code}")
                    main_lines.append(f"{self.indent()}_gc_temp_top = _main_tm;")

        main_lines.append("#ifdef BENCH_TIME")
        main_lines.append(f"{self.indent()}clock_gettime(CLOCK_MONOTONIC, &_bench_t1);")
        main_lines.append(f"{self.indent()}double _bench_ms = ((double)(_bench_t1.tv_sec - _bench_t0.tv_sec) * 1000.0) + ((double)(_bench_t1.tv_nsec - _bench_t0.tv_nsec) * 1e-6);")
        main_lines.append(f'{self.indent()}fprintf(stderr, "EXEC_MS=%.6f\\n", _bench_ms);')
        main_lines.append("#endif")
        main_lines.append(f"{self.indent()}gc_shutdown();")
        main_lines.append(f"{self.indent()}return 0;")
        self.indent_level = 0
        main_lines.append("}\n")

        lines: List[str] = []

        # 1. Header inclusion or embedded runtime
        if self.include_runtime:
            runtime_path = Path(__file__).parent / "runtime.h"
            if runtime_path.exists():
                with open(runtime_path, 'r', encoding='utf-8') as f:
                    lines.append(f.read())
            else:
                lines.append('#include "runtime.h"')
        else:
            lines.append('#include "runtime.h"')

        lines.append("\n/* Forward declarations for global variables */")
        for gvar in sorted(self.analyzer.global_vars):
            lines.append(f"static Value {self.c_ident(gvar)};")

        lines.append("\n/* Forward declarations for classes */")
        for cname in sorted(self.analyzer.classes.keys()):
            lines.append(f"static ObjClass* class_{cname};")

        lines.append("\n/* Forward declarations for top-level functions */")
        for fname, fnode in self.analyzer.top_functions.items():
            scope = self.analyzer.fn_scopes[id(fnode)]
            if scope.param_bindings:
                params_str = ", ".join(
                    f"Value _arg_{b.uid}" if b.is_captured else f"Value {b.c_val_name}"
                    for b in scope.param_bindings
                )
            else:
                params_str = "void"
            lines.append(f"static Value {self.c_fn_ident(fname)}({params_str});")
            lines.append(f"static Value _fnwrap_{fname}(int __argc, Value* __argv);")

        if self.closure_decls:
            lines.append("\n/* Forward declarations for closures & nested functions */")
            lines.extend(self.closure_decls)

        if self.analyzer.classes:
            lines.append("\n/* Forward declarations for class methods */")
            for cname, cnode in self.analyzer.classes.items():
                for method in cnode.methods:
                    lines.append(f"static Value _method_{cname}_{method.name}(Value this, int __argc, Value* __argv);")

        if self.closure_defs:
            lines.append("\n/* Closure & nested function implementations */")
            lines.extend(self.closure_defs)

        if method_impls:
            lines.append("\n/* Class method implementations */")
            lines.extend(method_impls)

        if fn_impls:
            lines.append("\n/* Function implementations */")
            lines.extend(fn_impls)

        lines.append("\n/* Main entrypoint */")
        lines.extend(main_lines)

        return "\n".join(lines)

    def transpile_method(self, class_name: str, method: FunctionDefNode) -> str:
        scope = self.analyzer.fn_scopes[id(method)]
        lines: List[str] = []
        lines.append(f"static Value _method_{class_name}_{method.name}(Value this, int __argc, Value* __argv) {{")
        self.indent_level = 1
        prev_scope = self.current_scope
        prev_try = self.try_depth
        prev_loops = self.loop_stack

        self.current_scope = scope
        self.try_depth = 0
        self.loop_stack = []

        lines.append(f"{self.indent()}(void)__argc; (void)__argv;")
        lines.append(f"{self.indent()}int _fn_rm = _gc_root_top;")
        lines.append(f"{self.indent()}int _fn_um = _gc_upval_root_top;")
        lines.append(f"{self.indent()}int _fn_tm = _gc_temp_top;")
        lines.append(f"{self.indent()}gc_push_root(&this);")

        raw_param_names: List[str] = []
        for idx, binding in enumerate(scope.param_bindings):
            raw_name = f"_arg_{binding.uid}" if binding.is_captured else binding.c_val_name
            raw_param_names.append(raw_name)
            lines.append(f"{self.indent()}Value {raw_name} = ({idx} < __argc) ? __argv[{idx}] : val_nil();")
            lines.append(f"{self.indent()}gc_push_root(&{raw_name});")

        if scope.this_binding and scope.this_binding.is_captured:
            lines.append(f"{self.indent()}ObjUpvalue* {scope.this_binding.c_uv_name} = val_make_upvalue(this);")
            lines.append(f"{self.indent()}gc_push_upval_root(&{scope.this_binding.c_uv_name});")

        for binding, raw_name in zip(scope.param_bindings, raw_param_names):
            if binding.is_captured:
                lines.append(f"{self.indent()}ObjUpvalue* {binding.c_uv_name} = val_make_upvalue({raw_name});")
                lines.append(f"{self.indent()}gc_push_upval_root(&{binding.c_uv_name});")

        lines.append(f"{self.indent()}_gc_temp_top = _fn_tm;")

        lines.extend(self._emit_stmt_list(id(method.body), method.body.statements, "_fn_tm"))

        lines.append(f"{self.indent()}_gc_root_top = _fn_rm;")
        lines.append(f"{self.indent()}_gc_upval_root_top = _fn_um;")
        lines.append(f"{self.indent()}_gc_temp_top = _fn_tm;")
        if method.name == "init":
            lines.append(f"{self.indent()}gc_push_temp_val(this);")
            lines.append(f"{self.indent()}return this;")
        else:
            lines.append(f"{self.indent()}return val_nil();")

        self.current_scope = prev_scope
        self.try_depth = prev_try
        self.loop_stack = prev_loops
        self.indent_level = 0
        lines.append("}\n")
        return "\n".join(lines)

    def _transpile_top_function(self, node: FunctionDefNode) -> str:
        scope = self.analyzer.fn_scopes[id(node)]
        lines: List[str] = []
        if scope.param_bindings:
            params_str = ", ".join(
                f"Value _arg_{b.uid}" if b.is_captured else f"Value {b.c_val_name}"
                for b in scope.param_bindings
            )
        else:
            params_str = "void"

        lines.append(f"static Value {self.c_fn_ident(node.name)}({params_str}) {{")
        self.indent_level = 1
        prev_scope = self.current_scope
        prev_try = self.try_depth
        prev_loops = self.loop_stack

        self.current_scope = scope
        self.try_depth = 0
        self.loop_stack = []

        lines.append(f"{self.indent()}int _fn_rm = _gc_root_top;")
        lines.append(f"{self.indent()}int _fn_um = _gc_upval_root_top;")
        lines.append(f"{self.indent()}int _fn_tm = _gc_temp_top;")

        # Root all incoming parameter Values first
        for b in scope.param_bindings:
            raw_name = f"_arg_{b.uid}" if b.is_captured else b.c_val_name
            lines.append(f"{self.indent()}gc_push_root(&{raw_name});")

        # Box captured parameters into heap ObjUpvalues
        for b in scope.param_bindings:
            if b.is_captured:
                lines.append(f"{self.indent()}ObjUpvalue* {b.c_uv_name} = val_make_upvalue(_arg_{b.uid});")
                lines.append(f"{self.indent()}gc_push_upval_root(&{b.c_uv_name});")

        if any(b.is_captured for b in scope.param_bindings):
            lines.append(f"{self.indent()}_gc_temp_top = _fn_tm;")

        lines.extend(self._emit_stmt_list(id(node.body), node.body.statements, "_fn_tm"))

        lines.append(f"{self.indent()}_gc_root_top = _fn_rm;")
        lines.append(f"{self.indent()}_gc_upval_root_top = _fn_um;")
        lines.append(f"{self.indent()}_gc_temp_top = _fn_tm;")
        lines.append(f"{self.indent()}return val_nil();")

        self.current_scope = prev_scope
        self.try_depth = prev_try
        self.loop_stack = prev_loops
        self.indent_level = 0
        lines.append("}")

        wrap_args = ", ".join(
            f"({idx} < __argc) ? __argv[{idx}] : val_nil()"
            for idx in range(len(node.params))
        )
        lines.append(f"static Value _fnwrap_{node.name}(int __argc, Value* __argv) {{")
        lines.append("    (void)__argc; (void)__argv;")
        lines.append(f"    return {self.c_fn_ident(node.name)}({wrap_args});")
        lines.append("}\n")
        return "\n".join(lines)

    def visit_ProgramNode(self, node: ProgramNode) -> str:
        return self.transpile(node)

    def visit_FunctionDefNode(self, node: FunctionDefNode) -> str:
        # Nested function inside a block / function / method / closure
        scope = self._emit_closure_def(node, node.params, node.body)
        closure_expr = self._emit_closure_creation(scope)
        binding = self.analyzer.decl_bindings[id(node)]
        if binding.is_captured:
            return f"{binding.c_uv_name}->value = {closure_expr};"
        return f"{binding.c_val_name} = {closure_expr};"

    def visit_LambdaNode(self, node: LambdaNode) -> str:
        scope = self._emit_closure_def(node, node.params, node.body)
        return self._emit_closure_creation(scope)

    def visit_ClassDefNode(self, node: ClassDefNode) -> str:
        return ""

    def visit_BlockNode(self, node: BlockNode) -> str:
        bid = self._next_block_id()
        rm = f"_brm_{bid}"
        um = f"_bum_{bid}"
        tm = f"_btm_{bid}"

        lines: List[str] = ["{"]
        self.indent_level += 1
        lines.append(f"{self.indent()}int {rm} = _gc_root_top;")
        lines.append(f"{self.indent()}int {um} = _gc_upval_root_top;")
        lines.append(f"{self.indent()}int {tm} = _gc_temp_top;")
        lines.extend(self._emit_stmt_list(id(node), node.statements, tm))
        lines.append(f"{self.indent()}_gc_root_top = {rm};")
        lines.append(f"{self.indent()}_gc_upval_root_top = {um};")
        lines.append(f"{self.indent()}_gc_temp_top = {tm};")
        self.indent_level -= 1
        lines.append(f"{self.indent()}}}")
        return "\n".join(lines)

    def visit_VarDeclarationNode(self, node: VarDeclarationNode) -> str:
        init_code = self.visit(node.initializer) if node.initializer else "val_nil()"
        binding = self.analyzer.decl_bindings[id(node)]
        if binding.is_global:
            return f"{binding.c_val_name} = {init_code};"
        if binding.is_captured:
            return (
                f"ObjUpvalue* {binding.c_uv_name} = val_make_upvalue({init_code});\n"
                f"{self.indent()}gc_push_upval_root(&{binding.c_uv_name});"
            )
        return (
            f"Value {binding.c_val_name} = {init_code};\n"
            f"{self.indent()}gc_push_root(&{binding.c_val_name});"
        )

    def _emit_binding_lvalue(self, res: Tuple[str, Any]) -> str:
        kind, payload = res
        if kind == "local":
            binding: VarBinding = payload
            if binding.is_captured:
                return f"{binding.c_uv_name}->value"
            return binding.c_val_name
        if kind == "upvalue":
            return f"__env[{payload}]->value"
        if kind == "global_var":
            return self.c_ident(payload)
        return self.c_ident(str(payload))

    def visit_AssignmentNode(self, node: AssignmentNode) -> str:
        val_code = self.visit(node.value)
        res = self.analyzer.ref_resolutions[id(node)]
        lhs = self._emit_binding_lvalue(res)
        return f"{lhs} = {val_code};"

    def visit_IfNode(self, node: IfNode) -> str:
        cond_code = self.visit(node.condition)
        lines: List[str] = []
        lines.append(f"if (val_is_truthy({cond_code})) {{")
        self.indent_level += 1
        then_code = self.transpile_statement(node.then_branch)
        if then_code:
            lines.append(f"{self.indent()}{then_code}")
        self.indent_level -= 1

        if node.else_branch:
            lines.append(f"{self.indent()}}} else {{")
            self.indent_level += 1
            else_code = self.transpile_statement(node.else_branch)
            if else_code:
                lines.append(f"{self.indent()}{else_code}")
            self.indent_level -= 1

        lines.append(f"{self.indent()}}}")
        return "\n".join(lines)

    def visit_WhileNode(self, node: WhileNode) -> str:
        lid = self._next_loop_id()
        lrm = f"_lrm_{lid}"
        lum = f"_lum_{lid}"
        ltm = f"_ltm_{lid}"

        cond_code = self.visit(node.condition)
        lines: List[str] = ["{"]
        self.indent_level += 1
        lines.append(f"{self.indent()}int {lrm} = _gc_root_top;")
        lines.append(f"{self.indent()}int {lum} = _gc_upval_root_top;")
        lines.append(f"{self.indent()}int {ltm} = _gc_temp_top;")

        if node.increment is not None:
            inc_node = node.increment.expression if isinstance(node.increment, ExpressionStmtNode) else node.increment
            inc_code = self.visit(inc_node).rstrip(';')
            lines.append(f"{self.indent()}for (; val_is_truthy({cond_code}); ({inc_code}), _gc_temp_top = {ltm}) {{")
        else:
            lines.append(f"{self.indent()}while (val_is_truthy({cond_code})) {{")

        self.indent_level += 1
        lines.append(f"{self.indent()}_gc_temp_top = {ltm};")
        self.loop_stack.append((lid, self.try_depth))
        body_code = self.transpile_statement(node.body)
        if body_code:
            lines.append(f"{self.indent()}{body_code}")
        self.loop_stack.pop()
        lines.append(f"{self.indent()}_gc_root_top = {lrm};")
        lines.append(f"{self.indent()}_gc_upval_root_top = {lum};")
        lines.append(f"{self.indent()}_gc_temp_top = {ltm};")
        self.indent_level -= 1
        lines.append(f"{self.indent()}}}")
        lines.append(f"{self.indent()}_gc_root_top = {lrm};")
        lines.append(f"{self.indent()}_gc_upval_root_top = {lum};")
        lines.append(f"{self.indent()}_gc_temp_top = {ltm};")
        self.indent_level -= 1
        lines.append(f"{self.indent()}}}")
        return "\n".join(lines)

    def visit_BreakNode(self, node: BreakNode) -> str:
        lid, loop_try = self.loop_stack[-1]
        diff = self.try_depth - loop_try
        parts: List[str] = []
        if diff > 0:
            parts.append(f"_exc_top -= {diff};")
        parts.append(f"_gc_root_top = _lrm_{lid};")
        parts.append(f"_gc_upval_root_top = _lum_{lid};")
        parts.append(f"_gc_temp_top = _ltm_{lid};")
        parts.append("break;")
        return "{ " + " ".join(parts) + " }"

    def visit_ContinueNode(self, node: ContinueNode) -> str:
        lid, loop_try = self.loop_stack[-1]
        diff = self.try_depth - loop_try
        parts: List[str] = []
        if diff > 0:
            parts.append(f"_exc_top -= {diff};")
        parts.append(f"_gc_root_top = _lrm_{lid};")
        parts.append(f"_gc_upval_root_top = _lum_{lid};")
        parts.append(f"_gc_temp_top = _ltm_{lid};")
        parts.append("continue;")
        return "{ " + " ".join(parts) + " }"

    def visit_ReturnNode(self, node: ReturnNode) -> str:
        if node.value is not None:
            val_expr = self.visit(node.value)
        elif (
            self.current_scope is not None
            and self.current_scope.kind == "method"
            and self.current_scope.name == "init"
        ):
            val_expr = "this"
        else:
            val_expr = "val_nil()"

        parts = [f"Value _ret_val = {val_expr};"]
        if self.try_depth > 0:
            parts.append(f"_exc_top -= {self.try_depth};")
        parts.append("_gc_root_top = _fn_rm;")
        parts.append("_gc_upval_root_top = _fn_um;")
        parts.append("_gc_temp_top = _fn_tm;")
        parts.append("gc_push_temp_val(_ret_val);")
        parts.append("return _ret_val;")
        return "{ " + " ".join(parts) + " }"

    def visit_PrintNode(self, node: PrintNode) -> str:
        expr_code = self.visit(node.expression)
        return f"val_print({expr_code});"

    def visit_ExpressionStmtNode(self, node: ExpressionStmtNode) -> str:
        expr_code = self.visit(node.expression)
        return f"{expr_code};"

    def visit_DebuggerNode(self, node: DebuggerNode) -> str:
        return '/* debugger statement */'

    def visit_TryCatchNode(self, node: TryCatchNode) -> str:
        tid = self._next_block_id()
        lines: List[str] = ["{"]
        self.indent_level += 1
        lines.append(f"{self.indent()}_exc_stack[_exc_top].gc_root_top = _gc_root_top;")
        lines.append(f"{self.indent()}_exc_stack[_exc_top].gc_upval_root_top = _gc_upval_root_top;")
        lines.append(f"{self.indent()}_exc_stack[_exc_top].gc_temp_top = _gc_temp_top;")
        lines.append(f"{self.indent()}if (setjmp(_exc_stack[_exc_top++].env) == 0) {{")
        self.indent_level += 1
        self.try_depth += 1
        lines.append(f"{self.indent()}int _trm_{tid} = _gc_root_top;")
        lines.append(f"{self.indent()}int _tum_{tid} = _gc_upval_root_top;")
        lines.append(f"{self.indent()}int _ttm_{tid} = _gc_temp_top;")
        lines.extend(self._emit_stmt_list(id(node.try_block), node.try_block.statements, f"_ttm_{tid}"))
        lines.append(f"{self.indent()}_gc_root_top = _trm_{tid};")
        lines.append(f"{self.indent()}_gc_upval_root_top = _tum_{tid};")
        lines.append(f"{self.indent()}_gc_temp_top = _ttm_{tid};")
        lines.append(f"{self.indent()}_exc_top--;")
        self.try_depth -= 1
        self.indent_level -= 1
        lines.append(f"{self.indent()}}} else {{")
        self.indent_level += 1
        lines.append(f"{self.indent()}int _crm_{tid} = _gc_root_top;")
        lines.append(f"{self.indent()}int _cum_{tid} = _gc_upval_root_top;")
        lines.append(f"{self.indent()}int _ctm_{tid} = _gc_temp_top;")
        if node.catch_var:
            binding = self.analyzer.decl_bindings[id(node)]
            if binding.is_captured:
                lines.append(f"{self.indent()}ObjUpvalue* {binding.c_uv_name} = val_make_upvalue(_current_exception);")
                lines.append(f"{self.indent()}gc_push_upval_root(&{binding.c_uv_name});")
                lines.append(f"{self.indent()}_gc_temp_top = _ctm_{tid};")
            else:
                lines.append(f"{self.indent()}Value {binding.c_val_name} = _current_exception;")
                lines.append(f"{self.indent()}gc_push_root(&{binding.c_val_name});")
        lines.extend(self._emit_stmt_list(id(node.catch_block), node.catch_block.statements, f"_ctm_{tid}"))
        lines.append(f"{self.indent()}_gc_root_top = _crm_{tid};")
        lines.append(f"{self.indent()}_gc_upval_root_top = _cum_{tid};")
        lines.append(f"{self.indent()}_gc_temp_top = _ctm_{tid};")
        self.indent_level -= 1
        lines.append(f"{self.indent()}}}")
        self.indent_level -= 1
        lines.append(f"{self.indent()}}}")
        return "\n".join(lines)

    def visit_ThrowNode(self, node: ThrowNode) -> str:
        expr_code = self.visit(node.expression)
        return f"val_throw({expr_code});"

    def visit_NumberNode(self, node: NumberNode) -> str:
        if isinstance(node.value, int):
            return f"val_int_val({node.value}LL)"
        return f"val_number({node.value})"

    def visit_StringNode(self, node: StringNode) -> str:
        return f'val_string("{escape_c_string(node.value)}")'

    def visit_BooleanNode(self, node: BooleanNode) -> str:
        return "val_bool(true)" if node.value else "val_bool(false)"

    def visit_NilNode(self, node: NilNode) -> str:
        return "val_nil()"

    def visit_VariableNode(self, node: VariableNode) -> str:
        res = self.analyzer.ref_resolutions[id(node)]
        kind, payload = res
        if kind == "local":
            binding: VarBinding = payload
            return f"{binding.c_uv_name}->value" if binding.is_captured else binding.c_val_name
        if kind == "upvalue":
            return f"__env[{payload}]->value"
        if kind == "global_fn":
            return f"val_function(_fnwrap_{payload})"
        if kind == "global_class":
            return f"(Value){{ VAL_CLASS, {{ .klass = class_{payload} }} }}"
        if kind == "const":
            return BUILTIN_CONSTS[payload]
        return self.c_ident(payload)

    def _emit_this_expr(self, node: ASTNode) -> str:
        res = self.analyzer.ref_resolutions.get(id(node))
        if res is not None:
            kind, payload = res
            if kind == "upvalue":
                return f"__env[{payload}]->value"
            if kind == "local":
                binding: VarBinding = payload
                return f"{binding.c_uv_name}->value" if binding.is_captured else "this"
        return "this"

    def visit_ThisNode(self, node: ThisNode) -> str:
        return self._emit_this_expr(node)

    def visit_SuperPropertyNode(self, node: SuperPropertyNode) -> str:
        cname = self.current_scope.class_name if self.current_scope else None
        if cname and cname in self.analyzer.classes:
            superclass_name = self.analyzer.classes[cname].superclass
            if superclass_name:
                this_expr = self._emit_this_expr(node)
                return f"val_class_find_method(class_{superclass_name}, \"{node.property_name}\")({this_expr}, 0, NULL)"
        return "val_nil()"

    def visit_BinaryOpNode(self, node: BinaryOpNode) -> str:
        left = self.visit(node.left)
        right = self.visit(node.right)
        op = node.operator

        if op == '+':
            return f"val_add({left}, {right})"
        elif op == '-':
            return f"val_sub({left}, {right})"
        elif op == '*':
            return f"val_mul({left}, {right})"
        elif op == '/':
            return f"val_div({left}, {right})"
        elif op == '%':
            return f"val_mod({left}, {right})"
        elif op == '==':
            return f"val_equal({left}, {right})"
        elif op == '!=':
            return f"val_not_equal({left}, {right})"
        elif op == '<':
            return f"val_less({left}, {right})"
        elif op == '<=':
            return f"val_less_equal({left}, {right})"
        elif op == '>':
            return f"val_greater({left}, {right})"
        elif op == '>=':
            return f"val_greater_equal({left}, {right})"
        elif op == 'and':
            return f"val_bool(val_is_truthy({left}) && val_is_truthy({right}))"
        elif op == 'or':
            return f"val_bool(val_is_truthy({left}) || val_is_truthy({right}))"
        else:
            return "val_nil()"

    def visit_UnaryOpNode(self, node: UnaryOpNode) -> str:
        operand = self.visit(node.operand)
        if node.operator == '-':
            return f"val_negate({operand})"
        elif node.operator in ('not', '!'):
            return f"val_not({operand})"
        return operand

    def visit_ListNode(self, node: ListNode) -> str:
        if not node.elements:
            return "val_make_list(0, NULL)"
        elems = ", ".join(self.visit(e) for e in node.elements)
        return f"val_make_list({len(node.elements)}, (Value[]){{ {elems} }})"

    def visit_DictNode(self, node: DictNode) -> str:
        if not node.entries:
            return "val_make_dict(0, NULL, NULL)"
        keys_str = ", ".join(f'"{escape_c_string(str(k.value if hasattr(k, "value") else k))}"' for k, _ in node.entries)
        vals_str = ", ".join(self.visit(v) for _, v in node.entries)
        return f"val_make_dict({len(node.entries)}, (const char*[]){{ {keys_str} }}, (Value[]){{ {vals_str} }})"

    def visit_IndexNode(self, node: IndexNode) -> str:
        target = self.visit(node.target)
        index = self.visit(node.index)
        return f"val_get_index({target}, {index})"

    def visit_IndexAssignmentNode(self, node: IndexAssignmentNode) -> str:
        target = self.visit(node.target)
        index = self.visit(node.index)
        val = self.visit(node.value)
        return f"val_set_index({target}, {index}, {val})"

    def visit_GetPropertyNode(self, node: GetPropertyNode) -> str:
        target = self.visit(node.target)
        return f"val_get_property({target}, \"{node.property_name}\")"

    def visit_SetPropertyNode(self, node: SetPropertyNode) -> str:
        target = self.visit(node.target)
        val = self.visit(node.value)
        return f"val_set_property({target}, \"{node.property_name}\", {val})"

    def visit_CallNode(self, node: CallNode) -> str:
        args_code = [self.visit(arg) for arg in node.arguments]

        # 1. Method call on property: obj.method(args...)
        if isinstance(node.callee, GetPropertyNode):
            obj = self.visit(node.callee.target)
            prop = node.callee.property_name
            args_arr = f"(Value[]){{ {', '.join(args_code)} }}" if args_code else "NULL"
            return f"val_call_method({obj}, \"{prop}\", {len(args_code)}, {args_arr})"

        # 2. Super method call: super.method(args...)
        if isinstance(node.callee, SuperPropertyNode):
            prop = node.callee.property_name
            cname = self.current_scope.class_name if self.current_scope else None
            if cname and cname in self.analyzer.classes:
                superclass_name = self.analyzer.classes[cname].superclass
                if superclass_name:
                    this_expr = self._emit_this_expr(node.callee)
                    args_arr = f"(Value[]){{ {', '.join(args_code)} }}" if args_code else "NULL"
                    return f"val_class_find_method(class_{superclass_name}, \"{prop}\")({this_expr}, {len(args_code)}, {args_arr})"

        # 3. Direct identifier calls (resolved lexically)
        if isinstance(node.callee, VariableNode):
            res = self.analyzer.ref_resolutions[id(node.callee)]
            kind, payload = res

            if kind == "global_class":
                args_arr = f"(Value[]){{ {', '.join(args_code)} }}" if args_code else "NULL"
                return f"val_instantiate(class_{payload}, {len(args_code)}, {args_arr})"

            if kind == "builtin":
                name = payload
                if name == "len" and len(args_code) == 1:
                    return f"val_len({args_code[0]})"
                elif name == "append" and len(args_code) == 2:
                    return f"val_append({args_code[0]}, {args_code[1]})"
                elif name == "pop" and len(args_code) == 1:
                    return f"val_pop({args_code[0]})"
                elif name == "keys" and len(args_code) == 1:
                    return f"val_keys({args_code[0]})"
                elif name == "values" and len(args_code) == 1:
                    return f"val_values({args_code[0]})"
                elif name == "str" and len(args_code) == 1:
                    return f"val_str({args_code[0]})"
                elif name == "int" and len(args_code) == 1:
                    return f"val_int({args_code[0]})"
                elif name == "float" and len(args_code) == 1:
                    return f"val_float({args_code[0]})"
                elif name == "type" and len(args_code) == 1:
                    return f"val_type_name({args_code[0]})"
                elif name == "clock" and len(args_code) == 0:
                    return "val_clock()"
                elif name == "abs" and len(args_code) == 1:
                    return f"val_abs({args_code[0]})"
                elif name == "sqrt" and len(args_code) == 1:
                    return f"val_sqrt({args_code[0]})"
                elif name == "min" and len(args_code) == 2:
                    return f"val_min({args_code[0]}, {args_code[1]})"
                elif name == "max" and len(args_code) == 2:
                    return f"val_max({args_code[0]}, {args_code[1]})"
                elif name == "read_file" and len(args_code) == 1:
                    return f"val_read_file({args_code[0]})"
                elif name == "write_file" and len(args_code) == 2:
                    return f"val_write_file({args_code[0]}, {args_code[1]})"
                elif name == "remove_file" and len(args_code) == 1:
                    return f"val_remove_file({args_code[0]})"
                elif name == "map" and len(args_code) == 2:
                    return f"val_map({args_code[0]}, {args_code[1]})"
                elif name == "filter" and len(args_code) == 2:
                    return f"val_filter({args_code[0]}, {args_code[1]})"
                elif name == "reduce" and len(args_code) == 2:
                    return f"val_reduce({args_code[0]}, {args_code[1]}, false, val_nil())"
                elif name == "reduce" and len(args_code) == 3:
                    return f"val_reduce({args_code[0]}, {args_code[1]}, true, {args_code[2]})"
                elif name == "gc" and len(args_code) == 0:
                    return "val_gc()"
                elif name == "gc_stats" and len(args_code) == 0:
                    return "val_gc_stats()"

            if kind == "global_fn":
                fnode = self.analyzer.top_functions[payload]
                expected = len(fnode.params)
                if len(args_code) == expected:
                    return f"{self.c_fn_ident(payload)}({', '.join(args_code)})"
                # Pad or trim via wrapper
                args_arr = f"(Value[]){{ {', '.join(args_code)} }}" if args_code else "NULL"
                return f"_fnwrap_{payload}({len(args_code)}, {args_arr})"

        # 4. Dynamic / first-class function, closure, or method call
        callee_code = self.visit(node.callee)
        args_arr = f"(Value[]){{ {', '.join(args_code)} }}" if args_code else "NULL"
        return f"val_call({callee_code}, {len(args_code)}, {args_arr})"
