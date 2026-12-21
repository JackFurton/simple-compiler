/*
 * Simple Compiler — Native C Bytecode Virtual Machine (c_vm)
 *
 * Executes compiled .langc bytecode files directly at native speed with:
 *   - Computed-goto threaded dispatch (GCC / Clang)
 *   - Unified Mark-and-Sweep Garbage Collector (iterative gray stack)
 *   - FNV-1a compact hash tables (O(1) lookup, insertion-order preserving)
 *   - Open/closed lexical upvalues, closures, classes, inheritance & exceptions
 *   - Zero external dependencies (built-in .langc JSON loader)
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* =========================================================================
 * Opcodes (must match src/opcodes.py)
 * ========================================================================= */

typedef enum {
    OP_CONSTANT      = 1,
    OP_NIL           = 2,
    OP_TRUE          = 3,
    OP_FALSE         = 4,
    OP_POP           = 5,
    OP_DUP           = 6,
    OP_EQUAL         = 7,
    OP_GREATER       = 8,
    OP_LESS          = 9,
    OP_ADD           = 10,
    OP_SUB           = 11,
    OP_MUL           = 12,
    OP_DIV           = 13,
    OP_MOD           = 14,
    OP_NOT           = 15,
    OP_NEGATE        = 16,
    OP_DEFINE_GLOBAL = 17,
    OP_GET_GLOBAL    = 18,
    OP_SET_GLOBAL    = 19,
    OP_GET_LOCAL     = 20,
    OP_SET_LOCAL     = 21,
    OP_JUMP          = 22,
    OP_JUMP_IF_FALSE = 23,
    OP_LOOP          = 24,
    OP_CLOSURE       = 25,
    OP_GET_UPVALUE   = 26,
    OP_SET_UPVALUE   = 27,
    OP_CLOSE_UPVALUE = 28,
    OP_CALL          = 29,
    OP_RETURN        = 30,
    OP_CLASS         = 31,
    OP_METHOD        = 32,
    OP_GET_PROPERTY  = 33,
    OP_SET_PROPERTY  = 34,
    OP_INHERIT       = 35,
    OP_GET_SUPER     = 36,
    OP_BUILD_LIST    = 37,
    OP_BUILD_MAP     = 38,
    OP_GET_INDEX     = 39,
    OP_SET_INDEX     = 40,
    OP_PRINT         = 41,
    OP_DEBUGGER      = 42,
    OP_PUSH_HANDLER  = 43,
    OP_POP_HANDLER   = 44,
    OP_THROW         = 45
} OpCode;

/* =========================================================================
 * Value & GC Object Definitions
 * ========================================================================= */

typedef enum {
    VAL_NIL,
    VAL_BOOL,
    VAL_INT,
    VAL_NUMBER,
    VAL_OBJ
} ValueType;

typedef enum {
    OBJ_STRING,
    OBJ_LIST,
    OBJ_DICT,
    OBJ_FUNCTION,
    OBJ_UPVALUE,
    OBJ_CLOSURE,
    OBJ_CLASS,
    OBJ_INSTANCE,
    OBJ_BOUND_METHOD,
    OBJ_NATIVE
} ObjType;

typedef struct Obj {
    ObjType type;
    bool is_marked;
    size_t size;
    struct Obj* next;
} Obj;

typedef struct Value {
    ValueType type;
    union {
        bool boolean;
        long long integer;
        double number;
        Obj* obj;
    } as;
} Value;

static inline uint32_t hash_cstr_len(const char* key, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)key[i];
        h *= 16777619u;
    }
    return h;
}

static inline uint32_t hash_cstr(const char* key) {
    return hash_cstr_len(key, strlen(key));
}

typedef struct TableEntry {
    char* key;
    uint32_t hash;
    Value value;
} TableEntry;

typedef struct Table {
    int count;
    int capacity;
    TableEntry* entries;
    int bucket_cap;
    int* buckets;
} Table;

typedef struct ObjString {
    Obj obj;
    int length;
    uint32_t hash;
    char chars[];
} ObjString;

typedef struct ObjList {
    Obj obj;
    int count;
    int capacity;
    Value* items;
} ObjList;

typedef struct ObjDict {
    Obj obj;
    Table table;
} ObjDict;

struct ObjClass;

typedef struct ObjFunction {
    Obj obj;
    char* name;
    int arity;
    int upvalue_count;
    uint8_t* code;
    int code_len;
    int* lines;
    int lines_len;
    Value* constants;
    int const_len;
    struct ObjClass* klass;
} ObjFunction;

typedef struct ObjUpvalue {
    Obj obj;
    int location;           /* >= 0 if open (index into vm->stack), -1 if closed */
    Value closed;
    struct ObjUpvalue* next_open;
} ObjUpvalue;

typedef struct ObjClosure {
    Obj obj;
    ObjFunction* fn;
    int upvalue_count;
    ObjUpvalue** upvalues;
} ObjClosure;

typedef struct ObjClass {
    Obj obj;
    char* name;
    struct ObjClass* superclass;
    Table methods;          /* name -> Value(OBJ_CLOSURE) */
} ObjClass;

typedef struct ObjInstance {
    Obj obj;
    ObjClass* klass;
    Table fields;
} ObjInstance;

typedef struct ObjBoundMethod {
    Obj obj;
    Value receiver;
    ObjClosure* method;
} ObjBoundMethod;

struct VM;
typedef bool (*NativeFn)(struct VM* vm, int argc, Value* args, Value* out);

typedef struct ObjNative {
    Obj obj;
    const char* name;
    NativeFn fn;
} ObjNative;

/* =========================================================================
 * VM State Structures
 * ========================================================================= */

#define VM_MAX_FRAMES 1024
#define VM_MAX_HANDLERS 256
#define VM_INITIAL_STACK 4096
#define GC_INITIAL_THRESHOLD (128 * 1024)

typedef struct CallFrame {
    ObjClosure* closure;
    uint8_t* ip;
    int slots;
} CallFrame;

typedef struct ExceptionHandler {
    int frame_index;
    int catch_ip;
    int stack_depth;
} ExceptionHandler;

typedef enum {
    RUN_OK,
    RUN_UNWIND,
    RUN_ERROR
} RunStatus;

typedef struct VM {
    Value* stack;
    int stack_top;
    int stack_cap;

    CallFrame frames[VM_MAX_FRAMES];
    int frame_count;

    ExceptionHandler handlers[VM_MAX_HANDLERS];
    int handler_count;

    ObjUpvalue* open_upvalues;

    Table globals;
    Table builtins;

    /* GC State */
    Obj* objects;
    size_t bytes_allocated;
    size_t next_gc;
    long long live_objects;
    long long total_allocations;
    long long total_freed;
    long long collections;
    bool gc_in_collection;
    bool gc_stress;
    bool gc_debug;
    bool gc_paused;

    Obj** gray_stack;
    int gray_count;
    int gray_cap;

    Value* temp_roots;
    int temp_top;
    int temp_cap;

    bool has_error;
    char error_msg[512];
} VM;

/* =========================================================================
 * Value Helpers
 * ========================================================================= */

static inline Value val_nil(void) {
    Value v; v.type = VAL_NIL; v.as.integer = 0; return v;
}

static inline Value val_bool(bool b) {
    Value v; v.type = VAL_BOOL; v.as.boolean = b; return v;
}

static inline Value val_int(long long n) {
    Value v; v.type = VAL_INT; v.as.integer = n; return v;
}

static inline Value val_number(double d) {
    Value v; v.type = VAL_NUMBER; v.as.number = d; return v;
}

static inline Value val_obj(Obj* o) {
    Value v; v.type = VAL_OBJ; v.as.obj = o; return v;
}

static inline bool is_obj_type(Value v, ObjType t) {
    return v.type == VAL_OBJ && v.as.obj != NULL && v.as.obj->type == t;
}

static inline bool is_numeric(Value v) {
    return v.type == VAL_INT || v.type == VAL_NUMBER;
}

static inline double as_double(Value v) {
    return v.type == VAL_INT ? (double)v.as.integer : v.as.number;
}

static inline bool val_is_truthy(Value v) {
    switch (v.type) {
        case VAL_NIL:    return false;
        case VAL_BOOL:   return v.as.boolean;
        case VAL_INT:    return v.as.integer != 0;
        case VAL_NUMBER: return v.as.number != 0.0;
        case VAL_OBJ:
            if (v.as.obj->type == OBJ_STRING) return ((ObjString*)v.as.obj)->length > 0;
            if (v.as.obj->type == OBJ_LIST) return ((ObjList*)v.as.obj)->count > 0;
            if (v.as.obj->type == OBJ_DICT) return ((ObjDict*)v.as.obj)->table.count > 0;
            return true;
    }
    return false;
}

static inline void vm_push(VM* vm, Value v) {
    if (vm->stack_top >= vm->stack_cap) {
        vm->stack_cap *= 2;
        vm->stack = (Value*)realloc(vm->stack, sizeof(Value) * (size_t)vm->stack_cap);
    }
    vm->stack[vm->stack_top++] = v;
}

static inline Value vm_pop(VM* vm) {
    return vm->stack[--vm->stack_top];
}

static inline Value vm_peek(VM* vm, int dist) {
    return vm->stack[vm->stack_top - 1 - dist];
}

static inline void vm_push_temp(VM* vm, Value v) {
    if (vm->temp_top >= vm->temp_cap) {
        vm->temp_cap = vm->temp_cap < 64 ? 64 : vm->temp_cap * 2;
        vm->temp_roots = (Value*)realloc(vm->temp_roots, sizeof(Value) * (size_t)vm->temp_cap);
    }
    vm->temp_roots[vm->temp_top++] = v;
}

/* =========================================================================
 * Compact Hash Table (O(1) lookup + insertion-order preserving)
 * ========================================================================= */

static inline void gc_adjust_bytes(VM* vm, size_t old_b, size_t new_b) {
    if (new_b >= old_b) {
        vm->bytes_allocated += (new_b - old_b);
    } else {
        size_t diff = old_b - new_b;
        vm->bytes_allocated = vm->bytes_allocated > diff ? vm->bytes_allocated - diff : 0;
    }
}

static inline void table_init(Table* t) {
    t->count = 0;
    t->capacity = 0;
    t->entries = NULL;
    t->bucket_cap = 0;
    t->buckets = NULL;
}

static inline size_t table_mem_bytes(const Table* t) {
    size_t b = (size_t)t->capacity * sizeof(TableEntry) + (size_t)t->bucket_cap * sizeof(int);
    for (int i = 0; i < t->count; i++) b += strlen(t->entries[i].key) + 1;
    return b;
}

static inline void table_free(VM* vm, Table* t) {
    size_t b = table_mem_bytes(t);
    for (int i = 0; i < t->count; i++) free(t->entries[i].key);
    free(t->entries);
    free(t->buckets);
    if (vm) gc_adjust_bytes(vm, b, 0);
    table_init(t);
}

static inline void table_rebuild(VM* vm, Table* t, int new_cap) {
    size_t old_b = (size_t)t->bucket_cap * sizeof(int);
    size_t new_b = (size_t)new_cap * sizeof(int);
    int* buckets = (int*)malloc(new_b);
    for (int i = 0; i < new_cap; i++) buckets[i] = -1;
    uint32_t mask = (uint32_t)(new_cap - 1);
    for (int i = 0; i < t->count; i++) {
        uint32_t idx = t->entries[i].hash & mask;
        while (buckets[idx] != -1) idx = (idx + 1) & mask;
        buckets[idx] = i;
    }
    free(t->buckets);
    t->buckets = buckets;
    t->bucket_cap = new_cap;
    if (vm) gc_adjust_bytes(vm, old_b, new_b);
}

static inline bool table_get_hashed(const Table* t, const char* key, uint32_t h, Value* out) {
    if (t->count == 0 || t->bucket_cap == 0) return false;
    uint32_t mask = (uint32_t)(t->bucket_cap - 1);
    uint32_t idx = h & mask;
    while (t->buckets[idx] != -1) {
        TableEntry* e = &t->entries[t->buckets[idx]];
        if (e->hash == h && strcmp(e->key, key) == 0) {
            if (out) *out = e->value;
            return true;
        }
        idx = (idx + 1) & mask;
    }
    return false;
}

static inline void table_set_hashed(VM* vm, Table* t, const char* key, uint32_t h, Value val) {
    if (t->bucket_cap == 0) {
        table_rebuild(vm, t, 16);
    } else if ((t->count + 1) * 4 >= t->bucket_cap * 3) {
        table_rebuild(vm, t, t->bucket_cap * 2);
    }
    uint32_t mask = (uint32_t)(t->bucket_cap - 1);
    uint32_t idx = h & mask;
    while (t->buckets[idx] != -1) {
        TableEntry* e = &t->entries[t->buckets[idx]];
        if (e->hash == h && strcmp(e->key, key) == 0) {
            e->value = val;
            return;
        }
        idx = (idx + 1) & mask;
    }
    if (t->count >= t->capacity) {
        int old_cap = t->capacity;
        int new_cap = old_cap < 8 ? 8 : old_cap * 2;
        t->entries = (TableEntry*)realloc(t->entries, sizeof(TableEntry) * (size_t)new_cap);
        t->capacity = new_cap;
        if (vm) gc_adjust_bytes(vm, (size_t)old_cap * sizeof(TableEntry), (size_t)new_cap * sizeof(TableEntry));
    }
    size_t klen = strlen(key) + 1;
    char* kcopy = (char*)malloc(klen);
    memcpy(kcopy, key, klen);
    if (vm) gc_adjust_bytes(vm, 0, klen);

    int eidx = t->count++;
    t->entries[eidx].key = kcopy;
    t->entries[eidx].hash = h;
    t->entries[eidx].value = val;
    t->buckets[idx] = eidx;
}

static inline void table_set(VM* vm, Table* t, const char* key, Value val) {
    table_set_hashed(vm, t, key, hash_cstr(key), val);
}

/* =========================================================================
 * Mark-and-Sweep Garbage Collector
 * ========================================================================= */

static inline void gc_mark_obj(VM* vm, Obj* obj) {
    if (!obj || obj->is_marked) return;
    obj->is_marked = true;
    if (vm->gray_count >= vm->gray_cap) {
        vm->gray_cap = vm->gray_cap < 64 ? 64 : vm->gray_cap * 2;
        vm->gray_stack = (Obj**)realloc(vm->gray_stack, sizeof(Obj*) * (size_t)vm->gray_cap);
    }
    vm->gray_stack[vm->gray_count++] = obj;
}

static inline void gc_mark_val(VM* vm, Value v) {
    if (v.type == VAL_OBJ && v.as.obj) {
        gc_mark_obj(vm, v.as.obj);
    }
}

static inline void gc_mark_table(VM* vm, const Table* t) {
    for (int i = 0; i < t->count; i++) {
        gc_mark_val(vm, t->entries[i].value);
    }
}

static void gc_blacken(VM* vm, Obj* obj) {
    switch (obj->type) {
        case OBJ_STRING:
        case OBJ_NATIVE:
            break;
        case OBJ_LIST: {
            ObjList* l = (ObjList*)obj;
            for (int i = 0; i < l->count; i++) gc_mark_val(vm, l->items[i]);
            break;
        }
        case OBJ_DICT: {
            ObjDict* d = (ObjDict*)obj;
            gc_mark_table(vm, &d->table);
            break;
        }
        case OBJ_FUNCTION: {
            ObjFunction* fn = (ObjFunction*)obj;
            for (int i = 0; i < fn->const_len; i++) gc_mark_val(vm, fn->constants[i]);
            if (fn->klass) gc_mark_obj(vm, (Obj*)fn->klass);
            break;
        }
        case OBJ_UPVALUE: {
            ObjUpvalue* uv = (ObjUpvalue*)obj;
            if (uv->location < 0) gc_mark_val(vm, uv->closed);
            break;
        }
        case OBJ_CLOSURE: {
            ObjClosure* cl = (ObjClosure*)obj;
            if (cl->fn) gc_mark_obj(vm, (Obj*)cl->fn);
            for (int i = 0; i < cl->upvalue_count; i++) {
                if (cl->upvalues[i]) gc_mark_obj(vm, (Obj*)cl->upvalues[i]);
            }
            break;
        }
        case OBJ_CLASS: {
            ObjClass* k = (ObjClass*)obj;
            if (k->superclass) gc_mark_obj(vm, (Obj*)k->superclass);
            gc_mark_table(vm, &k->methods);
            break;
        }
        case OBJ_INSTANCE: {
            ObjInstance* inst = (ObjInstance*)obj;
            if (inst->klass) gc_mark_obj(vm, (Obj*)inst->klass);
            gc_mark_table(vm, &inst->fields);
            break;
        }
        case OBJ_BOUND_METHOD: {
            ObjBoundMethod* bm = (ObjBoundMethod*)obj;
            gc_mark_val(vm, bm->receiver);
            if (bm->method) gc_mark_obj(vm, (Obj*)bm->method);
            break;
        }
    }
}

static void gc_free_obj(VM* vm, Obj* obj) {
    switch (obj->type) {
        case OBJ_STRING:
        case OBJ_NATIVE:
        case OBJ_UPVALUE:
        case OBJ_BOUND_METHOD:
            break;
        case OBJ_LIST: {
            ObjList* l = (ObjList*)obj;
            gc_adjust_bytes(vm, (size_t)l->capacity * sizeof(Value), 0);
            free(l->items);
            break;
        }
        case OBJ_DICT: {
            ObjDict* d = (ObjDict*)obj;
            table_free(vm, &d->table);
            break;
        }
        case OBJ_FUNCTION: {
            ObjFunction* fn = (ObjFunction*)obj;
            free(fn->name);
            free(fn->code);
            free(fn->lines);
            free(fn->constants);
            break;
        }
        case OBJ_CLOSURE: {
            ObjClosure* cl = (ObjClosure*)obj;
            if (cl->upvalues) {
                gc_adjust_bytes(vm, (size_t)cl->upvalue_count * sizeof(ObjUpvalue*), 0);
                free(cl->upvalues);
            }
            break;
        }
        case OBJ_CLASS: {
            ObjClass* k = (ObjClass*)obj;
            if (k->name) {
                gc_adjust_bytes(vm, strlen(k->name) + 1, 0);
                free(k->name);
            }
            table_free(vm, &k->methods);
            break;
        }
        case OBJ_INSTANCE: {
            ObjInstance* inst = (ObjInstance*)obj;
            table_free(vm, &inst->fields);
            break;
        }
    }
    gc_adjust_bytes(vm, obj->size, 0);
    free(obj);
}

static long long vm_gc_collect(VM* vm) {
    if (vm->gc_in_collection || vm->gc_paused) return 0;
    vm->gc_in_collection = true;

    size_t before = vm->bytes_allocated;
    long long freed = 0;

    /* 1. Mark VM roots */
    for (int i = 0; i < vm->stack_top; i++) gc_mark_val(vm, vm->stack[i]);
    for (int i = 0; i < vm->frame_count; i++) gc_mark_obj(vm, (Obj*)vm->frames[i].closure);
    for (ObjUpvalue* uv = vm->open_upvalues; uv != NULL; uv = uv->next_open) gc_mark_obj(vm, (Obj*)uv);
    gc_mark_table(vm, &vm->globals);
    gc_mark_table(vm, &vm->builtins);
    for (int i = 0; i < vm->temp_top; i++) gc_mark_val(vm, vm->temp_roots[i]);

    /* 2. Trace gray stack */
    while (vm->gray_count > 0) {
        Obj* o = vm->gray_stack[--vm->gray_count];
        gc_blacken(vm, o);
    }

    /* 3. Sweep unmarked objects */
    Obj* prev = NULL;
    Obj* curr = vm->objects;
    while (curr != NULL) {
        if (curr->is_marked) {
            curr->is_marked = false;
            prev = curr;
            curr = curr->next;
        } else {
            Obj* dead = curr;
            curr = curr->next;
            if (prev) prev->next = curr;
            else vm->objects = curr;
            gc_free_obj(vm, dead);
            vm->live_objects--;
            vm->total_freed++;
            freed++;
        }
    }

    vm->collections++;
    size_t next = vm->bytes_allocated * 2;
    vm->next_gc = next < GC_INITIAL_THRESHOLD ? GC_INITIAL_THRESHOLD : next;

    if (vm->gc_debug) {
        fprintf(stderr, "[C-VM GC] collect #%lld: freed %lld objs, %zu -> %zu bytes\n",
                vm->collections, freed, before, vm->bytes_allocated);
    }

    vm->gc_in_collection = false;
    return freed;
}

static Obj* gc_alloc(VM* vm, size_t size, ObjType type) {
    if (!vm->gc_paused && (vm->gc_stress || vm->bytes_allocated + size > vm->next_gc)) {
        vm_gc_collect(vm);
    }
    Obj* obj = (Obj*)malloc(size);
    if (!obj) {
        fprintf(stderr, "Fatal: C-VM out of memory (%zu bytes)\n", size);
        exit(1);
    }
    obj->type = type;
    obj->is_marked = false;
    obj->size = size;
    obj->next = vm->objects;
    vm->objects = obj;
    vm->bytes_allocated += size;
    vm->total_allocations++;
    vm->live_objects++;
    return obj;
}

/* =========================================================================
 * Object Constructors
 * ========================================================================= */

static ObjString* make_string_len(VM* vm, const char* s, int len) {
    ObjString* str = (ObjString*)gc_alloc(vm, sizeof(ObjString) + (size_t)len + 1, OBJ_STRING);
    str->length = len;
    str->hash = hash_cstr_len(s, (size_t)len);
    memcpy(str->chars, s, (size_t)len);
    str->chars[len] = '\0';
    return str;
}

static ObjString* make_string(VM* vm, const char* s) {
    if (!s) s = "";
    return make_string_len(vm, s, (int)strlen(s));
}

static ObjList* make_list(VM* vm, int initial_cap) {
    ObjList* l = (ObjList*)gc_alloc(vm, sizeof(ObjList), OBJ_LIST);
    l->count = 0;
    l->capacity = initial_cap < 8 ? 8 : initial_cap;
    size_t bytes = sizeof(Value) * (size_t)l->capacity;
    l->items = (Value*)malloc(bytes);
    gc_adjust_bytes(vm, 0, bytes);
    return l;
}

static inline void list_append(VM* vm, ObjList* l, Value v) {
    if (l->count >= l->capacity) {
        int old_c = l->capacity;
        int new_c = old_c < 8 ? 8 : old_c * 2;
        l->items = (Value*)realloc(l->items, sizeof(Value) * (size_t)new_c);
        l->capacity = new_c;
        gc_adjust_bytes(vm, sizeof(Value) * (size_t)old_c, sizeof(Value) * (size_t)new_c);
    }
    l->items[l->count++] = v;
}

static ObjDict* make_dict(VM* vm) {
    ObjDict* d = (ObjDict*)gc_alloc(vm, sizeof(ObjDict), OBJ_DICT);
    table_init(&d->table);
    return d;
}

static ObjFunction* make_function(VM* vm) {
    ObjFunction* fn = (ObjFunction*)gc_alloc(vm, sizeof(ObjFunction), OBJ_FUNCTION);
    fn->name = NULL;
    fn->arity = 0;
    fn->upvalue_count = 0;
    fn->code = NULL;
    fn->code_len = 0;
    fn->lines = NULL;
    fn->lines_len = 0;
    fn->constants = NULL;
    fn->const_len = 0;
    fn->klass = NULL;
    return fn;
}

static ObjUpvalue* make_upvalue(VM* vm, int stack_slot) {
    ObjUpvalue* uv = (ObjUpvalue*)gc_alloc(vm, sizeof(ObjUpvalue), OBJ_UPVALUE);
    uv->location = stack_slot;
    uv->closed = val_nil();
    uv->next_open = NULL;
    return uv;
}

static ObjClosure* make_closure(VM* vm, ObjFunction* fn) {
    int uv_count = fn->upvalue_count;
    ObjClosure* cl = (ObjClosure*)gc_alloc(vm, sizeof(ObjClosure), OBJ_CLOSURE);
    cl->fn = fn;
    cl->upvalue_count = uv_count;
    if (uv_count > 0) {
        size_t bytes = (size_t)uv_count * sizeof(ObjUpvalue*);
        cl->upvalues = (ObjUpvalue**)calloc((size_t)uv_count, sizeof(ObjUpvalue*));
        gc_adjust_bytes(vm, 0, bytes);
    } else {
        cl->upvalues = NULL;
    }
    return cl;
}

static ObjClass* make_class(VM* vm, const char* name) {
    ObjClass* k = (ObjClass*)gc_alloc(vm, sizeof(ObjClass), OBJ_CLASS);
    size_t nlen = strlen(name) + 1;
    k->name = (char*)malloc(nlen);
    memcpy(k->name, name, nlen);
    gc_adjust_bytes(vm, 0, nlen);
    k->superclass = NULL;
    table_init(&k->methods);
    return k;
}

static ObjInstance* make_instance(VM* vm, ObjClass* klass) {
    ObjInstance* inst = (ObjInstance*)gc_alloc(vm, sizeof(ObjInstance), OBJ_INSTANCE);
    inst->klass = klass;
    table_init(&inst->fields);
    return inst;
}

static ObjBoundMethod* make_bound_method(VM* vm, Value receiver, ObjClosure* method) {
    ObjBoundMethod* bm = (ObjBoundMethod*)gc_alloc(vm, sizeof(ObjBoundMethod), OBJ_BOUND_METHOD);
    bm->receiver = receiver;
    bm->method = method;
    return bm;
}

static ObjNative* make_native(VM* vm, const char* name, NativeFn fn) {
    ObjNative* n = (ObjNative*)gc_alloc(vm, sizeof(ObjNative), OBJ_NATIVE);
    n->name = name;
    n->fn = fn;
    return n;
}

static bool class_find_method(ObjClass* k, const char* name, uint32_t hash, Value* out) {
    ObjClass* curr = k;
    while (curr != NULL) {
        if (table_get_hashed(&curr->methods, name, hash, out)) return true;
        curr = curr->superclass;
    }
    return false;
}

/* =========================================================================
 * Formatting & Equality
 * ========================================================================= */

static char* val_to_cstr_depth(Value v, int depth) {
    char buf[256];
    switch (v.type) {
        case VAL_NIL:  return strdup("None");
        case VAL_BOOL: return strdup(v.as.boolean ? "True" : "False");
        case VAL_INT:
            snprintf(buf, sizeof(buf), "%lld", v.as.integer);
            return strdup(buf);
        case VAL_NUMBER: {
            double n = v.as.number;
            if (n == (long long)n) snprintf(buf, sizeof(buf), "%.1f", n);
            else snprintf(buf, sizeof(buf), "%g", n);
            return strdup(buf);
        }
        case VAL_OBJ: {
            Obj* o = v.as.obj;
            switch (o->type) {
                case OBJ_STRING:
                    return strdup(((ObjString*)o)->chars);
                case OBJ_LIST: {
                    if (depth > 16) return strdup("[...]");
                    ObjList* l = (ObjList*)o;
                    size_t cap = 64, len = 0;
                    char* out = (char*)malloc(cap);
                    out[len++] = '[';
                    for (int i = 0; i < l->count; i++) {
                        if (i > 0) {
                            if (len + 3 >= cap) { cap *= 2; out = (char*)realloc(out, cap); }
                            out[len++] = ','; out[len++] = ' ';
                        }
                        char* elem;
                        if (is_obj_type(l->items[i], OBJ_STRING)) {
                            ObjString* s = (ObjString*)l->items[i].as.obj;
                            elem = (char*)malloc((size_t)s->length + 3);
                            elem[0] = '\'';
                            memcpy(elem + 1, s->chars, (size_t)s->length);
                            elem[s->length + 1] = '\'';
                            elem[s->length + 2] = '\0';
                        } else {
                            elem = val_to_cstr_depth(l->items[i], depth + 1);
                        }
                        size_t elen = strlen(elem);
                        while (len + elen + 3 >= cap) { cap *= 2; out = (char*)realloc(out, cap); }
                        memcpy(out + len, elem, elen);
                        len += elen;
                        free(elem);
                    }
                    out[len++] = ']';
                    out[len] = '\0';
                    return out;
                }
                case OBJ_DICT: {
                    if (depth > 16) return strdup("{...}");
                    ObjDict* d = (ObjDict*)o;
                    size_t cap = 64, len = 0;
                    char* out = (char*)malloc(cap);
                    out[len++] = '{';
                    for (int i = 0; i < d->table.count; i++) {
                        if (i > 0) {
                            if (len + 3 >= cap) { cap *= 2; out = (char*)realloc(out, cap); }
                            out[len++] = ','; out[len++] = ' ';
                        }
                        const char* k = d->table.entries[i].key;
                        char* vs = val_to_cstr_depth(d->table.entries[i].value, depth + 1);
                        size_t needed = strlen(k) + strlen(vs) + 8;
                        while (len + needed >= cap) { cap *= 2; out = (char*)realloc(out, cap); }
                        len += (size_t)snprintf(out + len, cap - len, "'%s': %s", k, vs);
                        free(vs);
                    }
                    out[len++] = '}';
                    out[len] = '\0';
                    return out;
                }
                case OBJ_FUNCTION: {
                    ObjFunction* fn = (ObjFunction*)o;
                    snprintf(buf, sizeof(buf), "<fn %s>", fn->name ? fn->name : "");
                    return strdup(buf);
                }
                case OBJ_CLOSURE: {
                    ObjClosure* cl = (ObjClosure*)o;
                    snprintf(buf, sizeof(buf), "<fn %s>", cl->fn->name ? cl->fn->name : "");
                    return strdup(buf);
                }
                case OBJ_CLASS:
                    snprintf(buf, sizeof(buf), "<class %s>", ((ObjClass*)o)->name);
                    return strdup(buf);
                case OBJ_INSTANCE:
                    snprintf(buf, sizeof(buf), "<instance of %s>", ((ObjInstance*)o)->klass->name);
                    return strdup(buf);
                case OBJ_BOUND_METHOD:
                    return strdup("<bound method>");
                case OBJ_NATIVE:
                    return strdup("<native fn>");
                case OBJ_UPVALUE:
                    return strdup("<upvalue>");
            }
        }
    }
    return strdup("None");
}

static void val_print(Value v) {
    char* s = val_to_cstr_depth(v, 0);
    printf("%s\n", s);
    free(s);
}

static bool val_equal(Value a, Value b) {
    if (a.type == VAL_INT && b.type == VAL_INT) return a.as.integer == b.as.integer;
    if (is_numeric(a) && is_numeric(b)) return as_double(a) == as_double(b);
    if (a.type != b.type) return false;
    switch (a.type) {
        case VAL_NIL:  return true;
        case VAL_BOOL: return a.as.boolean == b.as.boolean;
        case VAL_OBJ: {
            if (a.as.obj == b.as.obj) return true;
            if (a.as.obj->type != b.as.obj->type) return false;
            if (a.as.obj->type == OBJ_STRING) {
                ObjString* sa = (ObjString*)a.as.obj;
                ObjString* sb = (ObjString*)b.as.obj;
                return sa->length == sb->length && sa->hash == sb->hash &&
                       memcmp(sa->chars, sb->chars, (size_t)sa->length) == 0;
            }
            if (a.as.obj->type == OBJ_LIST) {
                ObjList* la = (ObjList*)a.as.obj;
                ObjList* lb = (ObjList*)b.as.obj;
                if (la->count != lb->count) return false;
                for (int i = 0; i < la->count; i++) {
                    if (!val_equal(la->items[i], lb->items[i])) return false;
                }
                return true;
            }
            return false;
        }
        default: return false;
    }
}

/* =========================================================================
 * Runtime Error & Exception Unwinding
 * ========================================================================= */

static void close_upvalues(VM* vm, int last_slot) {
    while (vm->open_upvalues != NULL && vm->open_upvalues->location >= last_slot) {
        ObjUpvalue* uv = vm->open_upvalues;
        uv->closed = vm->stack[uv->location];
        uv->location = -1;
        vm->open_upvalues = uv->next_open;
    }
}

static ObjUpvalue* capture_upvalue(VM* vm, int slot) {
    ObjUpvalue* prev = NULL;
    ObjUpvalue* curr = vm->open_upvalues;
    while (curr != NULL && curr->location > slot) {
        prev = curr;
        curr = curr->next_open;
    }
    if (curr != NULL && curr->location == slot) {
        return curr;
    }
    ObjUpvalue* created = make_upvalue(vm, slot);
    created->next_open = curr;
    if (prev == NULL) vm->open_upvalues = created;
    else prev->next_open = created;
    return created;
}

static RunStatus vm_throw_value(VM* vm, Value err, int min_frames) {
    if (vm->handler_count > 0) {
        ExceptionHandler h = vm->handlers[--vm->handler_count];
        close_upvalues(vm, h.stack_depth);
        vm->frame_count = h.frame_index + 1;
        vm->stack_top = h.stack_depth;
        vm_push(vm, err);
        CallFrame* target = &vm->frames[vm->frame_count - 1];
        target->ip = target->closure->fn->code + h.catch_ip;
        if (h.frame_index < min_frames) {
            return RUN_UNWIND;
        }
        return RUN_OK;
    }
    char* msg = val_to_cstr_depth(err, 0);
    snprintf(vm->error_msg, sizeof(vm->error_msg), "Runtime error: %s", msg);
    free(msg);
    vm->has_error = true;
    return RUN_ERROR;
}

static RunStatus vm_runtime_error(VM* vm, int min_frames, const char* fmt, ...) {
    char buf[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);

    if (vm->handler_count > 0) {
        ObjString* s = make_string(vm, buf);
        return vm_throw_value(vm, val_obj((Obj*)s), min_frames);
    }
    snprintf(vm->error_msg, sizeof(vm->error_msg), "Runtime error: %s", buf);
    vm->has_error = true;
    return RUN_ERROR;
}

/* Forward declaration for re-entrant calls from native higher-order builtins */
static RunStatus vm_run(VM* vm, int min_frames, Value* out_result);
static RunStatus vm_call_value(VM* vm, Value callee, int argc, int min_frames);

static RunStatus vm_invoke_sync(VM* vm, Value callee, int argc, Value* args, Value* out) {
    int target_frames = vm->frame_count;
    vm_push(vm, callee);
    for (int i = 0; i < argc; i++) vm_push(vm, args[i]);
    RunStatus st = vm_call_value(vm, callee, argc, target_frames);
    if (st != RUN_OK) return st;
    if (vm->frame_count > target_frames) {
        return vm_run(vm, target_frames, out);
    }
    *out = vm_pop(vm);
    return RUN_OK;
}

/* =========================================================================
 * Built-in Native Functions
 * ========================================================================= */

static bool native_clock(VM* vm, int argc, Value* args, Value* out) {
    (void)vm; (void)argc; (void)args;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    *out = val_number((double)ts.tv_sec + (double)ts.tv_nsec * 1e-9);
    return true;
}

static bool native_len(VM* vm, int argc, Value* args, Value* out) {
    (void)vm;
    if (argc < 1) { *out = val_int(0); return true; }
    Value v = args[0];
    if (is_obj_type(v, OBJ_LIST)) { *out = val_int(((ObjList*)v.as.obj)->count); return true; }
    if (is_obj_type(v, OBJ_STRING)) { *out = val_int(((ObjString*)v.as.obj)->length); return true; }
    if (is_obj_type(v, OBJ_DICT)) { *out = val_int(((ObjDict*)v.as.obj)->table.count); return true; }
    *out = val_int(0);
    return true;
}

static bool native_append(VM* vm, int argc, Value* args, Value* out) {
    if (argc >= 2 && is_obj_type(args[0], OBJ_LIST)) {
        list_append(vm, (ObjList*)args[0].as.obj, args[1]);
    }
    *out = val_nil();
    return true;
}

static bool native_pop(VM* vm, int argc, Value* args, Value* out) {
    (void)vm;
    if (argc >= 1 && is_obj_type(args[0], OBJ_LIST)) {
        ObjList* l = (ObjList*)args[0].as.obj;
        if (l->count > 0) {
            *out = l->items[--l->count];
            return true;
        }
    }
    *out = val_nil();
    return true;
}

static bool native_keys(VM* vm, int argc, Value* args, Value* out) {
    int tm = vm->temp_top;
    ObjList* res = make_list(vm, 8);
    vm_push_temp(vm, val_obj((Obj*)res));
    if (argc >= 1 && is_obj_type(args[0], OBJ_DICT)) {
        vm_push_temp(vm, args[0]);
        ObjDict* d = (ObjDict*)args[0].as.obj;
        for (int i = 0; i < d->table.count; i++) {
            ObjString* s = make_string(vm, d->table.entries[i].key);
            list_append(vm, res, val_obj((Obj*)s));
        }
    }
    vm->temp_top = tm;
    *out = val_obj((Obj*)res);
    return true;
}

static bool native_values(VM* vm, int argc, Value* args, Value* out) {
    int tm = vm->temp_top;
    ObjList* res = make_list(vm, 8);
    vm_push_temp(vm, val_obj((Obj*)res));
    if (argc >= 1 && is_obj_type(args[0], OBJ_DICT)) {
        ObjDict* d = (ObjDict*)args[0].as.obj;
        for (int i = 0; i < d->table.count; i++) {
            list_append(vm, res, d->table.entries[i].value);
        }
    }
    vm->temp_top = tm;
    *out = val_obj((Obj*)res);
    return true;
}

static bool native_str(VM* vm, int argc, Value* args, Value* out) {
    if (argc < 1) { *out = val_obj((Obj*)make_string(vm, "")); return true; }
    char* s = val_to_cstr_depth(args[0], 0);
    ObjString* str = make_string(vm, s);
    free(s);
    *out = val_obj((Obj*)str);
    return true;
}

static bool native_int(VM* vm, int argc, Value* args, Value* out) {
    (void)vm;
    if (argc < 1) { *out = val_int(0); return true; }
    Value v = args[0];
    if (v.type == VAL_INT) { *out = v; return true; }
    if (v.type == VAL_NUMBER) { *out = val_int((long long)v.as.number); return true; }
    if (v.type == VAL_BOOL) { *out = val_int(v.as.boolean ? 1 : 0); return true; }
    if (is_obj_type(v, OBJ_STRING)) { *out = val_int(atoll(((ObjString*)v.as.obj)->chars)); return true; }
    *out = val_int(0);
    return true;
}

static bool native_float(VM* vm, int argc, Value* args, Value* out) {
    (void)vm;
    if (argc < 1) { *out = val_number(0.0); return true; }
    Value v = args[0];
    if (v.type == VAL_NUMBER) { *out = v; return true; }
    if (v.type == VAL_INT) { *out = val_number((double)v.as.integer); return true; }
    if (v.type == VAL_BOOL) { *out = val_number(v.as.boolean ? 1.0 : 0.0); return true; }
    if (is_obj_type(v, OBJ_STRING)) { *out = val_number(atof(((ObjString*)v.as.obj)->chars)); return true; }
    *out = val_number(0.0);
    return true;
}

static bool native_type(VM* vm, int argc, Value* args, Value* out) {
    if (argc < 1) { *out = val_obj((Obj*)make_string(vm, "nil")); return true; }
    Value v = args[0];
    const char* name = "object";
    switch (v.type) {
        case VAL_NIL: name = "nil"; break;
        case VAL_BOOL: name = "bool"; break;
        case VAL_INT:
        case VAL_NUMBER: name = "number"; break;
        case VAL_OBJ:
            switch (v.as.obj->type) {
                case OBJ_STRING: name = "string"; break;
                case OBJ_LIST: name = "list"; break;
                case OBJ_DICT: name = "dict"; break;
                case OBJ_CLASS: name = "class"; break;
                case OBJ_INSTANCE: name = "instance"; break;
                case OBJ_BOUND_METHOD: name = "method"; break;
                case OBJ_FUNCTION:
                case OBJ_CLOSURE:
                case OBJ_NATIVE: name = "function"; break;
                default: name = "object"; break;
            }
            break;
    }
    *out = val_obj((Obj*)make_string(vm, name));
    return true;
}

static bool native_abs(VM* vm, int argc, Value* args, Value* out) {
    (void)vm;
    if (argc < 1) { *out = val_int(0); return true; }
    if (args[0].type == VAL_INT) { *out = val_int(llabs(args[0].as.integer)); return true; }
    *out = val_number(fabs(as_double(args[0])));
    return true;
}

static bool native_sqrt(VM* vm, int argc, Value* args, Value* out) {
    (void)vm;
    *out = val_number(argc >= 1 ? sqrt(as_double(args[0])) : 0.0);
    return true;
}

static bool native_floor(VM* vm, int argc, Value* args, Value* out) {
    (void)vm;
    *out = val_int(argc >= 1 ? (long long)floor(as_double(args[0])) : 0);
    return true;
}

static bool native_ceil(VM* vm, int argc, Value* args, Value* out) {
    (void)vm;
    *out = val_int(argc >= 1 ? (long long)ceil(as_double(args[0])) : 0);
    return true;
}

static bool native_min(VM* vm, int argc, Value* args, Value* out) {
    (void)vm;
    if (argc < 2) { *out = argc == 1 ? args[0] : val_nil(); return true; }
    Value best = args[0];
    for (int i = 1; i < argc; i++) {
        if (as_double(args[i]) < as_double(best)) best = args[i];
    }
    *out = best;
    return true;
}

static bool native_max(VM* vm, int argc, Value* args, Value* out) {
    (void)vm;
    if (argc < 2) { *out = argc == 1 ? args[0] : val_nil(); return true; }
    Value best = args[0];
    for (int i = 1; i < argc; i++) {
        if (as_double(args[i]) > as_double(best)) best = args[i];
    }
    *out = best;
    return true;
}

static bool native_read_file(VM* vm, int argc, Value* args, Value* out) {
    if (argc < 1 || !is_obj_type(args[0], OBJ_STRING)) { *out = val_nil(); return true; }
    FILE* f = fopen(((ObjString*)args[0].as.obj)->chars, "rb");
    if (!f) { *out = val_nil(); return true; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* buf = (char*)malloc((size_t)sz + 1);
    size_t nr = fread(buf, 1, (size_t)sz, f);
    buf[nr] = '\0';
    fclose(f);
    *out = val_obj((Obj*)make_string_len(vm, buf, (int)nr));
    free(buf);
    return true;
}

static bool native_write_file(VM* vm, int argc, Value* args, Value* out) {
    (void)vm;
    if (argc < 2 || !is_obj_type(args[0], OBJ_STRING)) { *out = val_nil(); return true; }
    FILE* f = fopen(((ObjString*)args[0].as.obj)->chars, "wb");
    if (!f) { *out = val_nil(); return true; }
    char* text = val_to_cstr_depth(args[1], 0);
    fputs(text, f);
    free(text);
    fclose(f);
    *out = val_nil();
    return true;
}

static bool native_remove_file(VM* vm, int argc, Value* args, Value* out) {
    (void)vm;
    if (argc < 1 || !is_obj_type(args[0], OBJ_STRING)) { *out = val_bool(false); return true; }
    *out = val_bool(remove(((ObjString*)args[0].as.obj)->chars) == 0);
    return true;
}

static bool native_gc(VM* vm, int argc, Value* args, Value* out) {
    (void)argc; (void)args;
    *out = val_int(vm_gc_collect(vm));
    return true;
}

static bool native_gc_stats(VM* vm, int argc, Value* args, Value* out) {
    (void)argc; (void)args;
    long long live = vm->live_objects;
    long long bytes = (long long)vm->bytes_allocated;
    long long next_gc = (long long)vm->next_gc;
    long long colls = vm->collections;
    long long allocs = vm->total_allocations;
    long long freed = vm->total_freed;

    ObjDict* d = make_dict(vm);
    table_set(vm, &d->table, "live_objects", val_int(live));
    table_set(vm, &d->table, "bytes_allocated", val_int(bytes));
    table_set(vm, &d->table, "next_gc", val_int(next_gc));
    table_set(vm, &d->table, "collections", val_int(colls));
    table_set(vm, &d->table, "total_allocations", val_int(allocs));
    table_set(vm, &d->table, "total_freed", val_int(freed));
    *out = val_obj((Obj*)d);
    return true;
}

static bool native_map(VM* vm, int argc, Value* args, Value* out) {
    if (argc < 2) { *out = val_obj((Obj*)make_list(vm, 0)); return true; }
    Value fn = args[0];
    Value seq = args[1];
    if ((is_obj_type(args[0], OBJ_LIST) || is_obj_type(args[0], OBJ_STRING)) &&
        !(is_obj_type(args[1], OBJ_LIST) || is_obj_type(args[1], OBJ_STRING))) {
        seq = args[0];
        fn = args[1];
    }

    int tm = vm->temp_top;
    vm_push_temp(vm, fn);
    vm_push_temp(vm, seq);
    ObjList* res = make_list(vm, is_obj_type(seq, OBJ_LIST) ? ((ObjList*)seq.as.obj)->count : 8);
    vm_push_temp(vm, val_obj((Obj*)res));

    if (is_obj_type(seq, OBJ_LIST)) {
        ObjList* l = (ObjList*)seq.as.obj;
        for (int i = 0; i < l->count; i++) {
            Value call_args[1] = { l->items[i] };
            Value mapped = val_nil();
            RunStatus st = vm_invoke_sync(vm, fn, 1, call_args, &mapped);
            if (st != RUN_OK) { vm->temp_top = tm; return false; }
            list_append(vm, res, mapped);
        }
    } else if (is_obj_type(seq, OBJ_STRING)) {
        ObjString* s = (ObjString*)seq.as.obj;
        for (int i = 0; i < s->length; i++) {
            ObjString* ch = make_string_len(vm, &s->chars[i], 1);
            Value call_args[1] = { val_obj((Obj*)ch) };
            Value mapped = val_nil();
            RunStatus st = vm_invoke_sync(vm, fn, 1, call_args, &mapped);
            if (st != RUN_OK) { vm->temp_top = tm; return false; }
            list_append(vm, res, mapped);
        }
    }

    vm->temp_top = tm;
    *out = val_obj((Obj*)res);
    return true;
}

static bool native_filter(VM* vm, int argc, Value* args, Value* out) {
    if (argc < 2) { *out = val_obj((Obj*)make_list(vm, 0)); return true; }
    Value fn = args[0];
    Value seq = args[1];
    if ((is_obj_type(args[0], OBJ_LIST) || is_obj_type(args[0], OBJ_STRING)) &&
        !(is_obj_type(args[1], OBJ_LIST) || is_obj_type(args[1], OBJ_STRING))) {
        seq = args[0];
        fn = args[1];
    }

    int tm = vm->temp_top;
    vm_push_temp(vm, fn);
    vm_push_temp(vm, seq);
    ObjList* res = make_list(vm, 8);
    vm_push_temp(vm, val_obj((Obj*)res));

    if (is_obj_type(seq, OBJ_LIST)) {
        ObjList* l = (ObjList*)seq.as.obj;
        for (int i = 0; i < l->count; i++) {
            Value item = l->items[i];
            Value call_args[1] = { item };
            Value keep = val_nil();
            RunStatus st = vm_invoke_sync(vm, fn, 1, call_args, &keep);
            if (st != RUN_OK) { vm->temp_top = tm; return false; }
            if (val_is_truthy(keep)) list_append(vm, res, item);
        }
    }

    vm->temp_top = tm;
    *out = val_obj((Obj*)res);
    return true;
}

static bool native_reduce(VM* vm, int argc, Value* args, Value* out) {
    if (argc < 2) { *out = val_nil(); return true; }
    Value fn = args[0];
    Value seq = args[1];
    if ((is_obj_type(args[0], OBJ_LIST) || is_obj_type(args[0], OBJ_STRING)) &&
        !(is_obj_type(args[1], OBJ_LIST) || is_obj_type(args[1], OBJ_STRING))) {
        seq = args[0];
        fn = args[1];
    }
    bool has_init = argc >= 3;
    Value acc = has_init ? args[2] : val_nil();

    int tm = vm->temp_top;
    vm_push_temp(vm, fn);
    vm_push_temp(vm, seq);
    int acc_slot = vm->temp_top;
    vm_push_temp(vm, acc);

    if (is_obj_type(seq, OBJ_LIST)) {
        ObjList* l = (ObjList*)seq.as.obj;
        int start = 0;
        if (!has_init) {
            if (l->count == 0) {
                vm->temp_top = tm;
                vm_runtime_error(vm, 0, "reduce() of empty sequence with no initial value");
                return false;
            }
            acc = l->items[0];
            vm->temp_roots[acc_slot] = acc;
            start = 1;
        }
        for (int i = start; i < l->count; i++) {
            Value call_args[2] = { acc, l->items[i] };
            RunStatus st = vm_invoke_sync(vm, fn, 2, call_args, &acc);
            if (st != RUN_OK) { vm->temp_top = tm; return false; }
            vm->temp_roots[acc_slot] = acc;
        }
    }

    vm->temp_top = tm;
    *out = acc;
    return true;
}

/* =========================================================================
 * Call Dispatch
 * ========================================================================= */

static RunStatus vm_call_value(VM* vm, Value callee, int argc, int min_frames) {
    if (callee.type != VAL_OBJ || callee.as.obj == NULL) {
        return vm_runtime_error(vm, min_frames, "Can only call functions");
    }
    switch (callee.as.obj->type) {
        case OBJ_CLOSURE: {
            ObjClosure* cl = (ObjClosure*)callee.as.obj;
            if (argc != cl->fn->arity) {
                return vm_runtime_error(vm, min_frames, "Function '%s' expected %d arguments but got %d",
                                        cl->fn->name ? cl->fn->name : "", cl->fn->arity, argc);
            }
            if (vm->frame_count >= VM_MAX_FRAMES) {
                return vm_runtime_error(vm, min_frames, "Stack overflow: maximum recursion depth exceeded");
            }
            CallFrame* f = &vm->frames[vm->frame_count++];
            f->closure = cl;
            f->ip = cl->fn->code;
            f->slots = vm->stack_top - argc - 1;
            return RUN_OK;
        }
        case OBJ_CLASS: {
            ObjClass* k = (ObjClass*)callee.as.obj;
            ObjInstance* inst = make_instance(vm, k);
            Value init_val;
            if (class_find_method(k, "init", hash_cstr("init"), &init_val) && is_obj_type(init_val, OBJ_CLOSURE)) {
                ObjClosure* init_cl = (ObjClosure*)init_val.as.obj;
                if (argc != init_cl->fn->arity) {
                    return vm_runtime_error(vm, min_frames, "Class '%s' constructor expected %d arguments but got %d",
                                            k->name, init_cl->fn->arity, argc);
                }
                if (vm->frame_count >= VM_MAX_FRAMES) {
                    return vm_runtime_error(vm, min_frames, "Stack overflow");
                }
                int slots = vm->stack_top - argc - 1;
                vm->stack[slots] = val_obj((Obj*)inst);
                CallFrame* f = &vm->frames[vm->frame_count++];
                f->closure = init_cl;
                f->ip = init_cl->fn->code;
                f->slots = slots;
                return RUN_OK;
            }
            if (argc != 0) {
                return vm_runtime_error(vm, min_frames, "Class '%s' takes no constructor arguments", k->name);
            }
            vm->stack[vm->stack_top - 1] = val_obj((Obj*)inst);
            return RUN_OK;
        }
        case OBJ_BOUND_METHOD: {
            ObjBoundMethod* bm = (ObjBoundMethod*)callee.as.obj;
            ObjClosure* cl = bm->method;
            if (argc != cl->fn->arity) {
                return vm_runtime_error(vm, min_frames, "Method '%s' expected %d arguments but got %d",
                                        cl->fn->name ? cl->fn->name : "", cl->fn->arity, argc);
            }
            if (vm->frame_count >= VM_MAX_FRAMES) {
                return vm_runtime_error(vm, min_frames, "Stack overflow");
            }
            int slots = vm->stack_top - argc - 1;
            vm->stack[slots] = bm->receiver;
            CallFrame* f = &vm->frames[vm->frame_count++];
            f->closure = cl;
            f->ip = cl->fn->code;
            f->slots = slots;
            return RUN_OK;
        }
        case OBJ_NATIVE: {
            ObjNative* nat = (ObjNative*)callee.as.obj;
            Value* argv = &vm->stack[vm->stack_top - argc];
            Value result = val_nil();
            int pre_frame_count = vm->frame_count;
            bool ok = nat->fn(vm, argc, argv, &result);
            if (!ok) {
                if (vm->has_error) return RUN_ERROR;
                /* Exception unwound into an active handler */
                return (vm->frame_count <= min_frames) ? RUN_UNWIND : RUN_OK;
            }
            /* Only pop args if no unwind altered frames */
            if (vm->frame_count == pre_frame_count) {
                vm->stack_top -= (argc + 1);
                vm_push(vm, result);
            }
            return RUN_OK;
        }
        default:
            return vm_runtime_error(vm, min_frames, "Can only call functions");
    }
}

/* =========================================================================
 * Computed-Goto Threaded Dispatch Execution Loop
 * ========================================================================= */

static RunStatus vm_run(VM* vm, int min_frames, Value* out_result) {
    CallFrame* frame = &vm->frames[vm->frame_count - 1];
    uint8_t* ip = frame->ip;
    Value* constants = frame->closure->fn->constants;
    int slots = frame->slots;

    #define SYNC_FRAME() do { frame->ip = ip; } while (0)
    #define LOAD_FRAME() do { \
        frame = &vm->frames[vm->frame_count - 1]; \
        ip = frame->ip; \
        constants = frame->closure->fn->constants; \
        slots = frame->slots; \
    } while (0)
    #define READ_BYTE() (*ip++)
    #define READ_U16() (ip += 2, (uint16_t)(((uint16_t)ip[-2] << 8) | (uint16_t)ip[-1]))
    #define CHECK_STATUS(st_expr) do { \
        RunStatus _st = (st_expr); \
        if (_st == RUN_ERROR) return RUN_ERROR; \
        if (_st == RUN_UNWIND) return RUN_UNWIND; \
        LOAD_FRAME(); \
    } while (0)

#if defined(__GNUC__) || defined(__clang__)
    static void* dispatch_table[46] = {
        [0]                = &&L_INVALID,
        [OP_CONSTANT]      = &&L_OP_CONSTANT,
        [OP_NIL]           = &&L_OP_NIL,
        [OP_TRUE]          = &&L_OP_TRUE,
        [OP_FALSE]         = &&L_OP_FALSE,
        [OP_POP]           = &&L_OP_POP,
        [OP_DUP]           = &&L_OP_DUP,
        [OP_EQUAL]         = &&L_OP_EQUAL,
        [OP_GREATER]       = &&L_OP_GREATER,
        [OP_LESS]          = &&L_OP_LESS,
        [OP_ADD]           = &&L_OP_ADD,
        [OP_SUB]           = &&L_OP_SUB,
        [OP_MUL]           = &&L_OP_MUL,
        [OP_DIV]           = &&L_OP_DIV,
        [OP_MOD]           = &&L_OP_MOD,
        [OP_NOT]           = &&L_OP_NOT,
        [OP_NEGATE]        = &&L_OP_NEGATE,
        [OP_DEFINE_GLOBAL] = &&L_OP_DEFINE_GLOBAL,
        [OP_GET_GLOBAL]    = &&L_OP_GET_GLOBAL,
        [OP_SET_GLOBAL]    = &&L_OP_SET_GLOBAL,
        [OP_GET_LOCAL]     = &&L_OP_GET_LOCAL,
        [OP_SET_LOCAL]     = &&L_OP_SET_LOCAL,
        [OP_JUMP]          = &&L_OP_JUMP,
        [OP_JUMP_IF_FALSE] = &&L_OP_JUMP_IF_FALSE,
        [OP_LOOP]          = &&L_OP_LOOP,
        [OP_CLOSURE]       = &&L_OP_CLOSURE,
        [OP_GET_UPVALUE]   = &&L_OP_GET_UPVALUE,
        [OP_SET_UPVALUE]   = &&L_OP_SET_UPVALUE,
        [OP_CLOSE_UPVALUE] = &&L_OP_CLOSE_UPVALUE,
        [OP_CALL]          = &&L_OP_CALL,
        [OP_RETURN]        = &&L_OP_RETURN,
        [OP_CLASS]         = &&L_OP_CLASS,
        [OP_METHOD]        = &&L_OP_METHOD,
        [OP_GET_PROPERTY]  = &&L_OP_GET_PROPERTY,
        [OP_SET_PROPERTY]  = &&L_OP_SET_PROPERTY,
        [OP_INHERIT]       = &&L_OP_INHERIT,
        [OP_GET_SUPER]     = &&L_OP_GET_SUPER,
        [OP_BUILD_LIST]    = &&L_OP_BUILD_LIST,
        [OP_BUILD_MAP]     = &&L_OP_BUILD_MAP,
        [OP_GET_INDEX]     = &&L_OP_GET_INDEX,
        [OP_SET_INDEX]     = &&L_OP_SET_INDEX,
        [OP_PRINT]         = &&L_OP_PRINT,
        [OP_DEBUGGER]      = &&L_OP_DEBUGGER,
        [OP_PUSH_HANDLER]  = &&L_OP_PUSH_HANDLER,
        [OP_POP_HANDLER]   = &&L_OP_POP_HANDLER,
        [OP_THROW]         = &&L_OP_THROW
    };
    #define DISPATCH() do { \
        if (ip >= frame->closure->fn->code + frame->closure->fn->code_len) { \
            vm->frame_count--; \
            if (vm->frame_count <= min_frames) { if (out_result) *out_result = val_nil(); return RUN_OK; } \
            LOAD_FRAME(); \
        } \
        uint8_t _op = *ip++; \
        if (_op >= 46) goto L_INVALID; \
        goto *dispatch_table[_op]; \
    } while (0)

    DISPATCH();
#else
    #define DISPATCH() goto L_LOOP_TOP
    L_LOOP_TOP:
    if (ip >= frame->closure->fn->code + frame->closure->fn->code_len) {
        vm->frame_count--;
        if (vm->frame_count <= min_frames) { if (out_result) *out_result = val_nil(); return RUN_OK; }
        LOAD_FRAME();
    }
    switch (*ip++) {
        case OP_CONSTANT: goto L_OP_CONSTANT;
        case OP_NIL: goto L_OP_NIL;
        case OP_TRUE: goto L_OP_TRUE;
        case OP_FALSE: goto L_OP_FALSE;
        case OP_POP: goto L_OP_POP;
        case OP_DUP: goto L_OP_DUP;
        case OP_EQUAL: goto L_OP_EQUAL;
        case OP_GREATER: goto L_OP_GREATER;
        case OP_LESS: goto L_OP_LESS;
        case OP_ADD: goto L_OP_ADD;
        case OP_SUB: goto L_OP_SUB;
        case OP_MUL: goto L_OP_MUL;
        case OP_DIV: goto L_OP_DIV;
        case OP_MOD: goto L_OP_MOD;
        case OP_NOT: goto L_OP_NOT;
        case OP_NEGATE: goto L_OP_NEGATE;
        case OP_DEFINE_GLOBAL: goto L_OP_DEFINE_GLOBAL;
        case OP_GET_GLOBAL: goto L_OP_GET_GLOBAL;
        case OP_SET_GLOBAL: goto L_OP_SET_GLOBAL;
        case OP_GET_LOCAL: goto L_OP_GET_LOCAL;
        case OP_SET_LOCAL: goto L_OP_SET_LOCAL;
        case OP_JUMP: goto L_OP_JUMP;
        case OP_JUMP_IF_FALSE: goto L_OP_JUMP_IF_FALSE;
        case OP_LOOP: goto L_OP_LOOP;
        case OP_CLOSURE: goto L_OP_CLOSURE;
        case OP_GET_UPVALUE: goto L_OP_GET_UPVALUE;
        case OP_SET_UPVALUE: goto L_OP_SET_UPVALUE;
        case OP_CLOSE_UPVALUE: goto L_OP_CLOSE_UPVALUE;
        case OP_CALL: goto L_OP_CALL;
        case OP_RETURN: goto L_OP_RETURN;
        case OP_CLASS: goto L_OP_CLASS;
        case OP_METHOD: goto L_OP_METHOD;
        case OP_GET_PROPERTY: goto L_OP_GET_PROPERTY;
        case OP_SET_PROPERTY: goto L_OP_SET_PROPERTY;
        case OP_INHERIT: goto L_OP_INHERIT;
        case OP_GET_SUPER: goto L_OP_GET_SUPER;
        case OP_BUILD_LIST: goto L_OP_BUILD_LIST;
        case OP_BUILD_MAP: goto L_OP_BUILD_MAP;
        case OP_GET_INDEX: goto L_OP_GET_INDEX;
        case OP_SET_INDEX: goto L_OP_SET_INDEX;
        case OP_PRINT: goto L_OP_PRINT;
        case OP_DEBUGGER: goto L_OP_DEBUGGER;
        case OP_PUSH_HANDLER: goto L_OP_PUSH_HANDLER;
        case OP_POP_HANDLER: goto L_OP_POP_HANDLER;
        case OP_THROW: goto L_OP_THROW;
        default: goto L_INVALID;
    }
#endif

    L_OP_CONSTANT: {
        uint16_t idx = READ_U16();
        vm_push(vm, constants[idx]);
        DISPATCH();
    }

    L_OP_NIL:
        vm_push(vm, val_nil());
        DISPATCH();

    L_OP_TRUE:
        vm_push(vm, val_bool(true));
        DISPATCH();

    L_OP_FALSE:
        vm_push(vm, val_bool(false));
        DISPATCH();

    L_OP_POP:
        vm->stack_top--;
        DISPATCH();

    L_OP_DUP:
        vm_push(vm, vm->stack[vm->stack_top - 1]);
        DISPATCH();

    L_OP_GET_LOCAL: {
        uint16_t slot = READ_U16();
        vm_push(vm, vm->stack[slots + slot]);
        DISPATCH();
    }

    L_OP_SET_LOCAL: {
        uint16_t slot = READ_U16();
        vm->stack[slots + slot] = vm->stack[vm->stack_top - 1];
        DISPATCH();
    }

    L_OP_GET_UPVALUE: {
        uint16_t slot = READ_U16();
        ObjUpvalue* uv = frame->closure->upvalues[slot];
        vm_push(vm, uv->location >= 0 ? vm->stack[uv->location] : uv->closed);
        DISPATCH();
    }

    L_OP_SET_UPVALUE: {
        uint16_t slot = READ_U16();
        ObjUpvalue* uv = frame->closure->upvalues[slot];
        Value v = vm->stack[vm->stack_top - 1];
        if (uv->location >= 0) vm->stack[uv->location] = v;
        else uv->closed = v;
        DISPATCH();
    }

    L_OP_CLOSE_UPVALUE:
        close_upvalues(vm, vm->stack_top - 1);
        vm->stack_top--;
        DISPATCH();

    L_OP_DEFINE_GLOBAL: {
        ObjString* name = (ObjString*)constants[READ_U16()].as.obj;
        Value v = vm_pop(vm);
        table_set_hashed(vm, &vm->globals, name->chars, name->hash, v);
        DISPATCH();
    }

    L_OP_GET_GLOBAL: {
        ObjString* name = (ObjString*)constants[READ_U16()].as.obj;
        Value v;
        if (table_get_hashed(&vm->globals, name->chars, name->hash, &v)) {
            vm_push(vm, v);
            DISPATCH();
        }
        if (table_get_hashed(&vm->builtins, name->chars, name->hash, &v)) {
            vm_push(vm, v);
            DISPATCH();
        }
        SYNC_FRAME();
        CHECK_STATUS(vm_runtime_error(vm, min_frames, "Undefined variable '%s'", name->chars));
        DISPATCH();
    }

    L_OP_SET_GLOBAL: {
        ObjString* name = (ObjString*)constants[READ_U16()].as.obj;
        table_set_hashed(vm, &vm->globals, name->chars, name->hash, vm->stack[vm->stack_top - 1]);
        DISPATCH();
    }

    L_OP_EQUAL: {
        Value b = vm_pop(vm);
        Value a = vm_pop(vm);
        vm_push(vm, val_bool(val_equal(a, b)));
        DISPATCH();
    }

    L_OP_GREATER: {
        Value b = vm_pop(vm);
        Value a = vm_pop(vm);
        if (a.type == VAL_INT && b.type == VAL_INT) {
            vm_push(vm, val_bool(a.as.integer > b.as.integer));
            DISPATCH();
        }
        if (is_numeric(a) && is_numeric(b)) {
            vm_push(vm, val_bool(as_double(a) > as_double(b)));
            DISPATCH();
        }
        if (is_obj_type(a, OBJ_STRING) && is_obj_type(b, OBJ_STRING)) {
            vm_push(vm, val_bool(strcmp(((ObjString*)a.as.obj)->chars, ((ObjString*)b.as.obj)->chars) > 0));
            DISPATCH();
        }
        SYNC_FRAME();
        CHECK_STATUS(vm_runtime_error(vm, min_frames, "Operands must be two numbers or two strings"));
        DISPATCH();
    }

    L_OP_LESS: {
        Value b = vm_pop(vm);
        Value a = vm_pop(vm);
        if (a.type == VAL_INT && b.type == VAL_INT) {
            vm_push(vm, val_bool(a.as.integer < b.as.integer));
            DISPATCH();
        }
        if (is_numeric(a) && is_numeric(b)) {
            vm_push(vm, val_bool(as_double(a) < as_double(b)));
            DISPATCH();
        }
        if (is_obj_type(a, OBJ_STRING) && is_obj_type(b, OBJ_STRING)) {
            vm_push(vm, val_bool(strcmp(((ObjString*)a.as.obj)->chars, ((ObjString*)b.as.obj)->chars) < 0));
            DISPATCH();
        }
        SYNC_FRAME();
        CHECK_STATUS(vm_runtime_error(vm, min_frames, "Operands must be two numbers or two strings"));
        DISPATCH();
    }

    L_OP_ADD: {
        Value b = vm->stack[vm->stack_top - 1];
        Value a = vm->stack[vm->stack_top - 2];
        if (a.type == VAL_INT && b.type == VAL_INT) {
            vm->stack_top--;
            vm->stack[vm->stack_top - 1].as.integer = a.as.integer + b.as.integer;
            DISPATCH();
        }
        if (is_numeric(a) && is_numeric(b)) {
            vm->stack_top--;
            vm->stack[vm->stack_top - 1] = val_number(as_double(a) + as_double(b));
            DISPATCH();
        }
        if (is_obj_type(a, OBJ_STRING) || is_obj_type(b, OBJ_STRING)) {
            /* Keep a and b on stack across allocation so GC sees them */
            char* sa = val_to_cstr_depth(a, 0);
            char* sb = val_to_cstr_depth(b, 0);
            size_t la = strlen(sa), lb = strlen(sb);
            char* buf = (char*)malloc(la + lb + 1);
            memcpy(buf, sa, la);
            memcpy(buf + la, sb, lb + 1);
            free(sa); free(sb);
            ObjString* res = make_string_len(vm, buf, (int)(la + lb));
            free(buf);
            vm->stack_top -= 2;
            vm_push(vm, val_obj((Obj*)res));
            DISPATCH();
        }
        vm->stack_top -= 2;
        SYNC_FRAME();
        CHECK_STATUS(vm_runtime_error(vm, min_frames, "Operands must be numbers or strings"));
        DISPATCH();
    }

    L_OP_SUB: {
        Value b = vm->stack[vm->stack_top - 1];
        Value a = vm->stack[vm->stack_top - 2];
        if (a.type == VAL_INT && b.type == VAL_INT) {
            vm->stack_top--;
            vm->stack[vm->stack_top - 1].as.integer = a.as.integer - b.as.integer;
            DISPATCH();
        }
        if (is_numeric(a) && is_numeric(b)) {
            vm->stack_top--;
            vm->stack[vm->stack_top - 1] = val_number(as_double(a) - as_double(b));
            DISPATCH();
        }
        vm->stack_top -= 2;
        SYNC_FRAME();
        CHECK_STATUS(vm_runtime_error(vm, min_frames, "Operands must be numbers"));
        DISPATCH();
    }

    L_OP_MUL: {
        Value b = vm->stack[vm->stack_top - 1];
        Value a = vm->stack[vm->stack_top - 2];
        if (a.type == VAL_INT && b.type == VAL_INT) {
            vm->stack_top--;
            vm->stack[vm->stack_top - 1].as.integer = a.as.integer * b.as.integer;
            DISPATCH();
        }
        if (is_numeric(a) && is_numeric(b)) {
            vm->stack_top--;
            vm->stack[vm->stack_top - 1] = val_number(as_double(a) * as_double(b));
            DISPATCH();
        }
        if (is_obj_type(a, OBJ_STRING) && is_numeric(b)) {
            ObjString* sa = (ObjString*)a.as.obj;
            int times = (int)as_double(b);
            if (times <= 0) {
                ObjString* empty = make_string_len(vm, "", 0);
                vm->stack_top -= 2;
                vm_push(vm, val_obj((Obj*)empty));
                DISPATCH();
            }
            size_t slen = (size_t)sa->length;
            size_t total = slen * (size_t)times;
            char* buf = (char*)malloc(total + 1);
            for (int i = 0; i < times; i++) memcpy(buf + (size_t)i * slen, sa->chars, slen);
            buf[total] = '\0';
            ObjString* res = make_string_len(vm, buf, (int)total);
            free(buf);
            vm->stack_top -= 2;
            vm_push(vm, val_obj((Obj*)res));
            DISPATCH();
        }
        vm->stack_top -= 2;
        SYNC_FRAME();
        CHECK_STATUS(vm_runtime_error(vm, min_frames, "Operands must be numbers"));
        DISPATCH();
    }

    L_OP_DIV: {
        Value b = vm_pop(vm);
        Value a = vm_pop(vm);
        if (!is_numeric(a) || !is_numeric(b)) {
            SYNC_FRAME();
            CHECK_STATUS(vm_runtime_error(vm, min_frames, "Operands must be numbers"));
            DISPATCH();
        }
        double db = as_double(b);
        if (db == 0.0) {
            SYNC_FRAME();
            CHECK_STATUS(vm_runtime_error(vm, min_frames, "Division by zero"));
            DISPATCH();
        }
        vm_push(vm, val_number(as_double(a) / db));
        DISPATCH();
    }

    L_OP_MOD: {
        Value b = vm_pop(vm);
        Value a = vm_pop(vm);
        if (a.type == VAL_INT && b.type == VAL_INT) {
            if (b.as.integer == 0) {
                SYNC_FRAME();
                CHECK_STATUS(vm_runtime_error(vm, min_frames, "Modulo by zero"));
                DISPATCH();
            }
            vm_push(vm, val_int(a.as.integer % b.as.integer));
            DISPATCH();
        }
        if (!is_numeric(a) || !is_numeric(b)) {
            SYNC_FRAME();
            CHECK_STATUS(vm_runtime_error(vm, min_frames, "Operands must be numbers"));
            DISPATCH();
        }
        double db = as_double(b);
        if (db == 0.0) {
            SYNC_FRAME();
            CHECK_STATUS(vm_runtime_error(vm, min_frames, "Modulo by zero"));
            DISPATCH();
        }
        vm_push(vm, val_number(fmod(as_double(a), db)));
        DISPATCH();
    }

    L_OP_NOT:
        vm->stack[vm->stack_top - 1] = val_bool(!val_is_truthy(vm->stack[vm->stack_top - 1]));
        DISPATCH();

    L_OP_NEGATE: {
        Value v = vm->stack[vm->stack_top - 1];
        if (v.type == VAL_INT) {
            vm->stack[vm->stack_top - 1].as.integer = -v.as.integer;
            DISPATCH();
        }
        if (v.type == VAL_NUMBER) {
            vm->stack[vm->stack_top - 1].as.number = -v.as.number;
            DISPATCH();
        }
        vm->stack_top--;
        SYNC_FRAME();
        CHECK_STATUS(vm_runtime_error(vm, min_frames, "Operand must be a number"));
        DISPATCH();
    }

    L_OP_JUMP: {
        uint16_t offset = READ_U16();
        ip += offset;
        DISPATCH();
    }

    L_OP_JUMP_IF_FALSE: {
        uint16_t offset = READ_U16();
        if (!val_is_truthy(vm->stack[vm->stack_top - 1])) ip += offset;
        DISPATCH();
    }

    L_OP_LOOP: {
        uint16_t offset = READ_U16();
        ip -= offset;
        DISPATCH();
    }

    L_OP_CLOSURE: {
        uint16_t const_idx = READ_U16();
        ObjFunction* fn = (ObjFunction*)constants[const_idx].as.obj;
        ObjClosure* cl = make_closure(vm, fn);
        vm_push(vm, val_obj((Obj*)cl));
        for (int i = 0; i < fn->upvalue_count; i++) {
            uint8_t is_local = READ_BYTE();
            uint16_t idx = READ_U16();
            if (is_local) {
                cl->upvalues[i] = capture_upvalue(vm, slots + idx);
            } else {
                cl->upvalues[i] = frame->closure->upvalues[idx];
            }
        }
        DISPATCH();
    }

    L_OP_CALL: {
        uint8_t argc = READ_BYTE();
        SYNC_FRAME();
        CHECK_STATUS(vm_call_value(vm, vm_peek(vm, argc), argc, min_frames));
        DISPATCH();
    }

    L_OP_RETURN: {
        Value result = vm_pop(vm);
        close_upvalues(vm, slots);
        int prev_slots = slots;
        vm->frame_count--;
        while (vm->handler_count > 0 && vm->handlers[vm->handler_count - 1].frame_index >= vm->frame_count) {
            vm->handler_count--;
        }
        if (vm->frame_count <= min_frames) {
            vm->stack_top = prev_slots;
            if (out_result) *out_result = result;
            return RUN_OK;
        }
        vm->stack_top = prev_slots;
        vm_push(vm, result);
        LOAD_FRAME();
        DISPATCH();
    }

    L_OP_CLASS: {
        ObjString* name = (ObjString*)constants[READ_U16()].as.obj;
        ObjClass* k = make_class(vm, name->chars);
        vm_push(vm, val_obj((Obj*)k));
        DISPATCH();
    }

    L_OP_INHERIT: {
        Value super_val = vm_pop(vm);
        Value sub_val = vm_peek(vm, 0);
        if (!is_obj_type(super_val, OBJ_CLASS)) {
            SYNC_FRAME();
            CHECK_STATUS(vm_runtime_error(vm, min_frames, "Superclass must be a class"));
            DISPATCH();
        }
        ((ObjClass*)sub_val.as.obj)->superclass = (ObjClass*)super_val.as.obj;
        DISPATCH();
    }

    L_OP_METHOD: {
        ObjString* name = (ObjString*)constants[READ_U16()].as.obj;
        Value method = vm_peek(vm, 0);
        ObjClass* k = (ObjClass*)vm_peek(vm, 1).as.obj;
        table_set_hashed(vm, &k->methods, name->chars, name->hash, method);
        if (is_obj_type(method, OBJ_CLOSURE)) {
            ((ObjClosure*)method.as.obj)->fn->klass = k;
        }
        vm_pop(vm);
        DISPATCH();
    }

    L_OP_GET_PROPERTY: {
        ObjString* name = (ObjString*)constants[READ_U16()].as.obj;
        Value target = vm_peek(vm, 0);
        if (!is_obj_type(target, OBJ_INSTANCE)) {
            vm_pop(vm);
            SYNC_FRAME();
            CHECK_STATUS(vm_runtime_error(vm, min_frames, "Only instances have properties"));
            DISPATCH();
        }
        ObjInstance* inst = (ObjInstance*)target.as.obj;
        Value found;
        if (table_get_hashed(&inst->fields, name->chars, name->hash, &found)) {
            vm->stack[vm->stack_top - 1] = found;
            DISPATCH();
        }
        if (class_find_method(inst->klass, name->chars, name->hash, &found) && is_obj_type(found, OBJ_CLOSURE)) {
            ObjBoundMethod* bm = make_bound_method(vm, target, (ObjClosure*)found.as.obj);
            vm->stack[vm->stack_top - 1] = val_obj((Obj*)bm);
            DISPATCH();
        }
        vm_pop(vm);
        SYNC_FRAME();
        CHECK_STATUS(vm_runtime_error(vm, min_frames, "Undefined property '%s'", name->chars));
        DISPATCH();
    }

    L_OP_SET_PROPERTY: {
        ObjString* name = (ObjString*)constants[READ_U16()].as.obj;
        Value val = vm_pop(vm);
        Value target = vm_pop(vm);
        if (!is_obj_type(target, OBJ_INSTANCE)) {
            SYNC_FRAME();
            CHECK_STATUS(vm_runtime_error(vm, min_frames, "Only instances have fields"));
            DISPATCH();
        }
        ObjInstance* inst = (ObjInstance*)target.as.obj;
        table_set_hashed(vm, &inst->fields, name->chars, name->hash, val);
        vm_push(vm, val);
        DISPATCH();
    }

    L_OP_GET_SUPER: {
        ObjString* name = (ObjString*)constants[READ_U16()].as.obj;
        Value receiver = vm_peek(vm, 0);
        ObjClass* cur_k = frame->closure->fn->klass;
        if (!cur_k || !cur_k->superclass) {
            vm_pop(vm);
            SYNC_FRAME();
            CHECK_STATUS(vm_runtime_error(vm, min_frames, "Cannot resolve superclass"));
            DISPATCH();
        }
        Value found;
        if (!class_find_method(cur_k->superclass, name->chars, name->hash, &found) || !is_obj_type(found, OBJ_CLOSURE)) {
            vm_pop(vm);
            SYNC_FRAME();
            CHECK_STATUS(vm_runtime_error(vm, min_frames, "Undefined superclass property '%s'", name->chars));
            DISPATCH();
        }
        ObjBoundMethod* bm = make_bound_method(vm, receiver, (ObjClosure*)found.as.obj);
        vm->stack[vm->stack_top - 1] = val_obj((Obj*)bm);
        DISPATCH();
    }

    L_OP_BUILD_LIST: {
        uint16_t count = READ_U16();
        ObjList* l = make_list(vm, count);
        int base = vm->stack_top - count;
        for (int i = 0; i < count; i++) {
            l->items[i] = vm->stack[base + i];
        }
        l->count = count;
        vm->stack_top = base;
        vm_push(vm, val_obj((Obj*)l));
        DISPATCH();
    }

    L_OP_BUILD_MAP: {
        uint16_t count = READ_U16();
        ObjDict* d = make_dict(vm);
        int base = vm->stack_top - count * 2;
        int tm = vm->temp_top;
        vm_push_temp(vm, val_obj((Obj*)d));
        for (int i = 0; i < count; i++) {
            Value k = vm->stack[base + i * 2];
            Value v = vm->stack[base + i * 2 + 1];
            if (is_obj_type(k, OBJ_STRING)) {
                ObjString* ks = (ObjString*)k.as.obj;
                table_set_hashed(vm, &d->table, ks->chars, ks->hash, v);
            } else {
                char* ks = val_to_cstr_depth(k, 0);
                table_set(vm, &d->table, ks, v);
                free(ks);
            }
        }
        vm->temp_top = tm;
        vm->stack_top = base;
        vm_push(vm, val_obj((Obj*)d));
        DISPATCH();
    }

    L_OP_GET_INDEX: {
        Value index = vm_peek(vm, 0);
        Value target = vm_peek(vm, 1);
        if (is_obj_type(target, OBJ_LIST) && is_numeric(index)) {
            ObjList* l = (ObjList*)target.as.obj;
            int idx = (int)as_double(index);
            if (idx < 0) idx += l->count;
            if (idx >= 0 && idx < l->count) {
                vm->stack_top -= 2;
                vm_push(vm, l->items[idx]);
                DISPATCH();
            }
            vm->stack_top -= 2;
            SYNC_FRAME();
            CHECK_STATUS(vm_runtime_error(vm, min_frames, "List index out of range"));
            DISPATCH();
        }
        if (is_obj_type(target, OBJ_DICT) && is_obj_type(index, OBJ_STRING)) {
            ObjDict* d = (ObjDict*)target.as.obj;
            ObjString* ks = (ObjString*)index.as.obj;
            Value found;
            if (table_get_hashed(&d->table, ks->chars, ks->hash, &found)) {
                vm->stack_top -= 2;
                vm_push(vm, found);
                DISPATCH();
            }
            vm->stack_top -= 2;
            SYNC_FRAME();
            CHECK_STATUS(vm_runtime_error(vm, min_frames, "KeyError: '%s'", ks->chars));
            DISPATCH();
        }
        if (is_obj_type(target, OBJ_STRING) && is_numeric(index)) {
            ObjString* s = (ObjString*)target.as.obj;
            int idx = (int)as_double(index);
            if (idx < 0) idx += s->length;
            if (idx >= 0 && idx < s->length) {
                ObjString* ch = make_string_len(vm, &s->chars[idx], 1);
                vm->stack_top -= 2;
                vm_push(vm, val_obj((Obj*)ch));
                DISPATCH();
            }
            vm->stack_top -= 2;
            SYNC_FRAME();
            CHECK_STATUS(vm_runtime_error(vm, min_frames, "String index out of range"));
            DISPATCH();
        }
        vm->stack_top -= 2;
        SYNC_FRAME();
        CHECK_STATUS(vm_runtime_error(vm, min_frames, "Invalid index operation"));
        DISPATCH();
    }

    L_OP_SET_INDEX: {
        Value val = vm_pop(vm);
        Value index = vm_pop(vm);
        Value target = vm_pop(vm);
        if (is_obj_type(target, OBJ_LIST) && is_numeric(index)) {
            ObjList* l = (ObjList*)target.as.obj;
            int idx = (int)as_double(index);
            if (idx < 0) idx += l->count;
            if (idx >= 0 && idx < l->count) {
                l->items[idx] = val;
                vm_push(vm, val);
                DISPATCH();
            }
            SYNC_FRAME();
            CHECK_STATUS(vm_runtime_error(vm, min_frames, "List assignment index out of range"));
            DISPATCH();
        }
        if (is_obj_type(target, OBJ_DICT) && is_obj_type(index, OBJ_STRING)) {
            ObjDict* d = (ObjDict*)target.as.obj;
            ObjString* ks = (ObjString*)index.as.obj;
            table_set_hashed(vm, &d->table, ks->chars, ks->hash, val);
            vm_push(vm, val);
            DISPATCH();
        }
        SYNC_FRAME();
        CHECK_STATUS(vm_runtime_error(vm, min_frames, "Invalid index assignment"));
        DISPATCH();
    }

    L_OP_PRINT: {
        Value v = vm_pop(vm);
        val_print(v);
        DISPATCH();
    }

    L_OP_DEBUGGER:
        DISPATCH();

    L_OP_PUSH_HANDLER: {
        uint16_t offset = READ_U16();
        int catch_ip = (int)(ip - frame->closure->fn->code) + offset;
        if (vm->handler_count < VM_MAX_HANDLERS) {
            ExceptionHandler* h = &vm->handlers[vm->handler_count++];
            h->frame_index = vm->frame_count - 1;
            h->catch_ip = catch_ip;
            h->stack_depth = vm->stack_top;
        }
        DISPATCH();
    }

    L_OP_POP_HANDLER:
        if (vm->handler_count > 0) vm->handler_count--;
        DISPATCH();

    L_OP_THROW: {
        Value err = vm_pop(vm);
        SYNC_FRAME();
        CHECK_STATUS(vm_throw_value(vm, err, min_frames));
        DISPATCH();
    }

    L_INVALID:
        SYNC_FRAME();
        vm_runtime_error(vm, min_frames, "Invalid opcode byte: %u", (unsigned)ip[-1]);
        return RUN_ERROR;

    #undef SYNC_FRAME
    #undef LOAD_FRAME
    #undef READ_BYTE
    #undef READ_U16
    #undef CHECK_STATUS
    #undef DISPATCH
}

/* =========================================================================
 * Built-in .langc JSON Loader
 * ========================================================================= */

typedef struct JsonReader {
    const char* src;
    size_t pos;
    size_t len;
} JsonReader;

static void jr_skip_ws(JsonReader* r) {
    while (r->pos < r->len) {
        char c = r->src[r->pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') r->pos++;
        else break;
    }
}

static bool jr_expect(JsonReader* r, char ch) {
    jr_skip_ws(r);
    if (r->pos < r->len && r->src[r->pos] == ch) { r->pos++; return true; }
    return false;
}

static char* jr_parse_string(JsonReader* r, int* out_len) {
    jr_skip_ws(r);
    if (r->pos >= r->len || r->src[r->pos] != '"') return NULL;
    r->pos++;
    size_t cap = 64, len = 0;
    char* buf = (char*)malloc(cap);
    while (r->pos < r->len) {
        char c = r->src[r->pos++];
        if (c == '"') {
            buf[len] = '\0';
            if (out_len) *out_len = (int)len;
            return buf;
        }
        if (c == '\\' && r->pos < r->len) {
            char esc = r->src[r->pos++];
            switch (esc) {
                case '"': c = '"'; break;
                case '\\': c = '\\'; break;
                case '/': c = '/'; break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                case 'u': {
                    unsigned int code = 0;
                    for (int i = 0; i < 4 && r->pos < r->len; i++) {
                        char h = r->src[r->pos++];
                        code <<= 4;
                        if (h >= '0' && h <= '9') code |= (unsigned int)(h - '0');
                        else if (h >= 'a' && h <= 'f') code |= (unsigned int)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') code |= (unsigned int)(h - 'A' + 10);
                    }
                    if (len + 4 >= cap) { cap *= 2; buf = (char*)realloc(buf, cap); }
                    if (code < 0x80) {
                        buf[len++] = (char)code;
                    } else if (code < 0x800) {
                        buf[len++] = (char)(0xC0 | (code >> 6));
                        buf[len++] = (char)(0x80 | (code & 0x3F));
                    } else {
                        buf[len++] = (char)(0xE0 | (code >> 12));
                        buf[len++] = (char)(0x80 | ((code >> 6) & 0x3F));
                        buf[len++] = (char)(0x80 | (code & 0x3F));
                    }
                    continue;
                }
                default: c = esc; break;
            }
        }
        if (len + 2 >= cap) { cap *= 2; buf = (char*)realloc(buf, cap); }
        buf[len++] = c;
    }
    free(buf);
    return NULL;
}

static Value jr_parse_number(JsonReader* r) {
    jr_skip_ws(r);
    size_t start = r->pos;
    bool is_float = false;
    if (r->pos < r->len && r->src[r->pos] == '-') r->pos++;
    while (r->pos < r->len && r->src[r->pos] >= '0' && r->src[r->pos] <= '9') r->pos++;
    if (r->pos < r->len && r->src[r->pos] == '.') {
        is_float = true;
        r->pos++;
        while (r->pos < r->len && r->src[r->pos] >= '0' && r->src[r->pos] <= '9') r->pos++;
    }
    if (r->pos < r->len && (r->src[r->pos] == 'e' || r->src[r->pos] == 'E')) {
        is_float = true;
        r->pos++;
        if (r->pos < r->len && (r->src[r->pos] == '+' || r->src[r->pos] == '-')) r->pos++;
        while (r->pos < r->len && r->src[r->pos] >= '0' && r->src[r->pos] <= '9') r->pos++;
    }
    size_t nlen = r->pos - start;
    char tmp[128];
    if (nlen >= sizeof(tmp)) nlen = sizeof(tmp) - 1;
    memcpy(tmp, r->src + start, nlen);
    tmp[nlen] = '\0';
    if (is_float) return val_number(strtod(tmp, NULL));
    return val_int(strtoll(tmp, NULL, 10));
}

static void jr_skip_value(JsonReader* r);

static void jr_skip_value(JsonReader* r) {
    jr_skip_ws(r);
    if (r->pos >= r->len) return;
    char c = r->src[r->pos];
    if (c == '"') {
        char* s = jr_parse_string(r, NULL);
        free(s);
    } else if (c == '{') {
        r->pos++;
        jr_skip_ws(r);
        if (r->pos < r->len && r->src[r->pos] == '}') { r->pos++; return; }
        while (r->pos < r->len) {
            char* k = jr_parse_string(r, NULL);
            free(k);
            jr_expect(r, ':');
            jr_skip_value(r);
            jr_skip_ws(r);
            if (r->pos < r->len && r->src[r->pos] == ',') { r->pos++; continue; }
            if (r->pos < r->len && r->src[r->pos] == '}') { r->pos++; break; }
            break;
        }
    } else if (c == '[') {
        r->pos++;
        jr_skip_ws(r);
        if (r->pos < r->len && r->src[r->pos] == ']') { r->pos++; return; }
        while (r->pos < r->len) {
            jr_skip_value(r);
            jr_skip_ws(r);
            if (r->pos < r->len && r->src[r->pos] == ',') { r->pos++; continue; }
            if (r->pos < r->len && r->src[r->pos] == ']') { r->pos++; break; }
            break;
        }
    } else if (c == 't') { r->pos += 4; }
    else if (c == 'f') { r->pos += 5; }
    else if (c == 'n') { r->pos += 4; }
    else { (void)jr_parse_number(r); }
}

static ObjFunction* jr_parse_function(VM* vm, JsonReader* r);

static Value jr_parse_constant(VM* vm, JsonReader* r) {
    jr_expect(r, '{');
    char* ctype = NULL;
    Value cval = val_nil();
    jr_skip_ws(r);
    while (r->pos < r->len && r->src[r->pos] != '}') {
        char* k = jr_parse_string(r, NULL);
        jr_expect(r, ':');
        if (k && strcmp(k, "type") == 0) {
            free(ctype);
            ctype = jr_parse_string(r, NULL);
        } else if (k && strcmp(k, "value") == 0) {
            jr_skip_ws(r);
            char c = r->src[r->pos];
            if (c == '{') {
                ObjFunction* fn = jr_parse_function(vm, r);
                cval = val_obj((Obj*)fn);
            } else if (c == '"') {
                int slen = 0;
                char* s = jr_parse_string(r, &slen);
                cval = val_obj((Obj*)make_string_len(vm, s ? s : "", slen));
                free(s);
            } else if (c == 't') {
                r->pos += 4;
                cval = val_bool(true);
            } else if (c == 'f') {
                r->pos += 5;
                cval = val_bool(false);
            } else if (c == 'n') {
                r->pos += 4;
                cval = val_nil();
            } else {
                cval = jr_parse_number(r);
            }
        } else {
            jr_skip_value(r);
        }
        free(k);
        jr_skip_ws(r);
        if (r->pos < r->len && r->src[r->pos] == ',') r->pos++;
    }
    jr_expect(r, '}');
    free(ctype);
    return cval;
}

static ObjFunction* jr_parse_function(VM* vm, JsonReader* r) {
    if (!jr_expect(r, '{')) return NULL;
    ObjFunction* fn = make_function(vm);

    jr_skip_ws(r);
    while (r->pos < r->len && r->src[r->pos] != '}') {
        char* key = jr_parse_string(r, NULL);
        jr_expect(r, ':');
        if (key && strcmp(key, "name") == 0) {
            fn->name = jr_parse_string(r, NULL);
        } else if (key && strcmp(key, "arity") == 0) {
            fn->arity = (int)jr_parse_number(r).as.integer;
        } else if (key && strcmp(key, "upvalue_count") == 0) {
            fn->upvalue_count = (int)jr_parse_number(r).as.integer;
        } else if (key && strcmp(key, "code") == 0) {
            jr_expect(r, '[');
            int cap = 64, len = 0;
            uint8_t* code = (uint8_t*)malloc((size_t)cap);
            jr_skip_ws(r);
            while (r->pos < r->len && r->src[r->pos] != ']') {
                if (len >= cap) { cap *= 2; code = (uint8_t*)realloc(code, (size_t)cap); }
                code[len++] = (uint8_t)jr_parse_number(r).as.integer;
                jr_skip_ws(r);
                if (r->pos < r->len && r->src[r->pos] == ',') r->pos++;
            }
            jr_expect(r, ']');
            fn->code = code;
            fn->code_len = len;
        } else if (key && strcmp(key, "lines") == 0) {
            jr_expect(r, '[');
            int cap = 64, len = 0;
            int* lines = (int*)malloc(sizeof(int) * (size_t)cap);
            jr_skip_ws(r);
            while (r->pos < r->len && r->src[r->pos] != ']') {
                if (len >= cap) { cap *= 2; lines = (int*)realloc(lines, sizeof(int) * (size_t)cap); }
                lines[len++] = (int)jr_parse_number(r).as.integer;
                jr_skip_ws(r);
                if (r->pos < r->len && r->src[r->pos] == ',') r->pos++;
            }
            jr_expect(r, ']');
            fn->lines = lines;
            fn->lines_len = len;
        } else if (key && strcmp(key, "constants") == 0) {
            jr_expect(r, '[');
            int cap = 16, len = 0;
            Value* consts = (Value*)malloc(sizeof(Value) * (size_t)cap);
            jr_skip_ws(r);
            while (r->pos < r->len && r->src[r->pos] != ']') {
                if (len >= cap) { cap *= 2; consts = (Value*)realloc(consts, sizeof(Value) * (size_t)cap); }
                consts[len++] = jr_parse_constant(vm, r);
                jr_skip_ws(r);
                if (r->pos < r->len && r->src[r->pos] == ',') r->pos++;
            }
            jr_expect(r, ']');
            fn->constants = consts;
            fn->const_len = len;
        } else {
            jr_skip_value(r);
        }
        free(key);
        jr_skip_ws(r);
        if (r->pos < r->len && r->src[r->pos] == ',') r->pos++;
    }
    jr_expect(r, '}');
    return fn;
}

static ObjFunction* load_langc_file(VM* vm, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Error: Cannot open bytecode file '%s'\n", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 7) {
        fclose(f);
        fprintf(stderr, "Error: Invalid .langc file '%s' (too short)\n", path);
        return NULL;
    }
    char* buf = (char*)malloc((size_t)sz + 1);
    size_t nr = fread(buf, 1, (size_t)sz, f);
    buf[nr] = '\0';
    fclose(f);

    const char magic[7] = { 'L', 'A', 'N', 'G', 'C', '\x01', '\x00' };
    if (memcmp(buf, magic, 7) != 0) {
        free(buf);
        fprintf(stderr, "Error: Invalid .langc magic header in '%s'\n", path);
        return NULL;
    }

    vm->gc_paused = true;
    JsonReader reader = { buf + 7, 0, nr - 7 };
    ObjFunction* fn = jr_parse_function(vm, &reader);
    vm->gc_paused = false;
    free(buf);
    return fn;
}

/* =========================================================================
 * VM Initialization, Shutdown & CLI Main
 * ========================================================================= */

static void register_native(VM* vm, const char* name, NativeFn fn) {
    ObjNative* nat = make_native(vm, name, fn);
    table_set(vm, &vm->builtins, name, val_obj((Obj*)nat));
}

static void vm_init(VM* vm) {
    memset(vm, 0, sizeof(VM));
    vm->stack_cap = VM_INITIAL_STACK;
    vm->stack = (Value*)malloc(sizeof(Value) * (size_t)vm->stack_cap);
    vm->next_gc = GC_INITIAL_THRESHOLD;
    table_init(&vm->globals);
    table_init(&vm->builtins);

    vm->gc_paused = true;
    table_set(vm, &vm->globals, "PI", val_number(3.14159265358979323846));
    table_set(vm, &vm->globals, "E", val_number(2.71828182845904523536));

    register_native(vm, "clock", native_clock);
    register_native(vm, "len", native_len);
    register_native(vm, "append", native_append);
    register_native(vm, "pop", native_pop);
    register_native(vm, "keys", native_keys);
    register_native(vm, "values", native_values);
    register_native(vm, "str", native_str);
    register_native(vm, "int", native_int);
    register_native(vm, "float", native_float);
    register_native(vm, "type", native_type);
    register_native(vm, "abs", native_abs);
    register_native(vm, "sqrt", native_sqrt);
    register_native(vm, "floor", native_floor);
    register_native(vm, "ceil", native_ceil);
    register_native(vm, "min", native_min);
    register_native(vm, "max", native_max);
    register_native(vm, "read_file", native_read_file);
    register_native(vm, "write_file", native_write_file);
    register_native(vm, "remove_file", native_remove_file);
    register_native(vm, "map", native_map);
    register_native(vm, "filter", native_filter);
    register_native(vm, "reduce", native_reduce);
    register_native(vm, "gc", native_gc);
    register_native(vm, "gc_stats", native_gc_stats);
    vm->gc_paused = false;
}

static void vm_free(VM* vm) {
    Obj* curr = vm->objects;
    while (curr != NULL) {
        Obj* next = curr->next;
        gc_free_obj(vm, curr);
        curr = next;
    }
    vm->objects = NULL;
    table_free(vm, &vm->globals);
    table_free(vm, &vm->builtins);
    free(vm->stack);
    free(vm->gray_stack);
    free(vm->temp_roots);
}

int main(int argc, char** argv) {
    const char* file_path = NULL;
    bool gc_stress = false;
    bool gc_debug = false;
    bool print_time = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gc-stress") == 0) gc_stress = true;
        else if (strcmp(argv[i], "--gc-debug") == 0) gc_debug = true;
        else if (strcmp(argv[i], "--time") == 0) print_time = true;
        else file_path = argv[i];
    }

    if (!file_path) {
        fprintf(stderr, "Usage: lang_vm [--gc-stress] [--gc-debug] [--time] <file.langc>\n");
        return 1;
    }

    VM vm;
    vm_init(&vm);
    vm.gc_stress = gc_stress;
    vm.gc_debug = gc_debug;

    ObjFunction* main_fn = load_langc_file(&vm, file_path);
    if (!main_fn) {
        vm_free(&vm);
        return 1;
    }

    vm_push(&vm, val_obj((Obj*)main_fn));
    ObjClosure* main_cl = make_closure(&vm, main_fn);
    vm.stack[vm.stack_top - 1] = val_obj((Obj*)main_cl);
    CallFrame* root = &vm.frames[vm.frame_count++];
    root->closure = main_cl;
    root->ip = main_fn->code;
    root->slots = 0;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    Value result = val_nil();
    RunStatus st = vm_run(&vm, 0, &result);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed_ms = ((double)(t1.tv_sec - t0.tv_sec) * 1000.0) +
                        ((double)(t1.tv_nsec - t0.tv_nsec) * 1e-6);

    if (print_time) {
        fprintf(stderr, "EXEC_MS=%.6f\n", elapsed_ms);
    }

    int exit_code = 0;
    if (st == RUN_ERROR || vm.has_error) {
        fprintf(stderr, "%s\n", vm.error_msg);
        exit_code = 1;
    }

    vm_free(&vm);
    return exit_code;
}
