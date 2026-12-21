#ifndef SIMPLE_RUNTIME_H
#define SIMPLE_RUNTIME_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <setjmp.h>

/* =========================================================================
 * Value & Heap Object Types
 * ========================================================================= */

typedef enum {
    VAL_NIL,
    VAL_BOOL,
    VAL_INT,
    VAL_NUMBER,
    VAL_STRING,
    VAL_LIST,
    VAL_DICT,
    VAL_CLASS,
    VAL_INSTANCE,
    VAL_METHOD,
    VAL_FUNCTION,
    VAL_CLOSURE
} ValueType;

typedef enum {
    OBJ_STRING,
    OBJ_LIST,
    OBJ_DICT,
    OBJ_CLASS,
    OBJ_INSTANCE,
    OBJ_METHOD,
    OBJ_UPVALUE,
    OBJ_CLOSURE
} ObjType;

typedef struct Obj {
    ObjType type;
    bool is_marked;
    size_t size;
    struct Obj* next;
} Obj;

struct ObjString;
struct ObjList;
struct ObjDict;
struct ObjClass;
struct ObjInstance;
struct ObjMethod;
struct ObjUpvalue;
struct ObjClosure;
struct Value;

typedef struct Value (*FunctionFn)(int arg_count, struct Value* args);
typedef struct Value (*ClosureFn)(struct ObjUpvalue** env, int arg_count, struct Value* args);
typedef struct Value (*MethodFn)(struct Value receiver, int arg_count, struct Value* args);

typedef struct Value {
    ValueType type;
    union {
        bool boolean;
        long long integer;
        double number;
        struct ObjString* string;
        struct ObjList* list;
        struct ObjDict* dict;
        struct ObjClass* klass;
        struct ObjInstance* instance;
        struct ObjMethod* method;
        FunctionFn function;
        struct ObjClosure* closure;
    } as;
} Value;

/* =========================================================================
 * Dynamic Compact Hash Tables (O(1) lookup + insertion-order preserving)
 * ========================================================================= */

static inline uint32_t hash_cstr(const char* key) {
    uint32_t hash = 2166136261u;
    for (const unsigned char* p = (const unsigned char*)key; *p; p++) {
        hash ^= (uint32_t)(*p);
        hash *= 16777619u;
    }
    return hash;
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

typedef struct MethodEntry {
    char* name;
    uint32_t hash;
    MethodFn fn;
} MethodEntry;

typedef struct MethodTable {
    int count;
    int capacity;
    MethodEntry* entries;
    int bucket_cap;
    int* buckets;
} MethodTable;

/* =========================================================================
 * Concrete GC-Managed Heap Objects (all start with Obj header)
 * ========================================================================= */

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

typedef struct ObjClass {
    Obj obj;
    char* name;
    struct ObjClass* superclass;
    MethodTable methods;
} ObjClass;

typedef struct ObjInstance {
    Obj obj;
    ObjClass* klass;
    Table fields;
} ObjInstance;

typedef struct ObjMethod {
    Obj obj;
    Value receiver;
    MethodFn fn;
} ObjMethod;

typedef struct ObjUpvalue {
    Obj obj;
    Value value;
} ObjUpvalue;

typedef struct ObjClosure {
    Obj obj;
    ClosureFn fn;
    int upvalue_count;
    ObjUpvalue** upvalues;
} ObjClosure;

/* =========================================================================
 * Garbage Collector State & Shadow Root Stacks
 * ========================================================================= */

#ifndef GC_INITIAL_THRESHOLD
#define GC_INITIAL_THRESHOLD (64 * 1024)
#endif

static Obj* _gc_objects = NULL;
static size_t _gc_bytes_allocated = 0;
static size_t _gc_next_gc = GC_INITIAL_THRESHOLD;
static long long _gc_live_objects = 0;
static long long _gc_total_allocations = 0;
static long long _gc_total_freed = 0;
static long long _gc_collections = 0;
static bool _gc_in_collection = false;

#ifdef GC_STRESS
static bool _gc_stress = true;
#else
static bool _gc_stress = false;
#endif

#ifdef GC_DEBUG
static bool _gc_debug = true;
#else
static bool _gc_debug = false;
#endif

/* Shadow stack for named Value* roots (globals, locals, params) */
static Value** _gc_roots = NULL;
static int _gc_root_top = 0;
static int _gc_root_cap = 0;

/* Shadow stack for ObjUpvalue** roots (boxed local variables) */
static ObjUpvalue*** _gc_upval_roots = NULL;
static int _gc_upval_root_top = 0;
static int _gc_upval_root_cap = 0;

/* Registry for ObjClass** roots */
static ObjClass*** _gc_class_roots = NULL;
static int _gc_class_root_top = 0;
static int _gc_class_root_cap = 0;

/* Temporary root stack protecting in-flight expression allocations */
static Obj** _gc_temps = NULL;
static int _gc_temp_top = 0;
static int _gc_temp_cap = 0;

/* Iterative mark worklist (gray stack) */
static Obj** _gc_gray_stack = NULL;
static int _gc_gray_count = 0;
static int _gc_gray_cap = 0;

/* Exception state (declared early so GC can mark _current_exception) */
typedef struct ExceptionFrame {
    jmp_buf env;
    int gc_root_top;
    int gc_upval_root_top;
    int gc_temp_top;
} ExceptionFrame;

static ExceptionFrame _exc_stack[256];
static int _exc_top = 0;
static Value _current_exception = { VAL_NIL, { 0 } };

static inline void gc_push_root(Value* slot) {
    if (_gc_root_top >= _gc_root_cap) {
        _gc_root_cap = _gc_root_cap < 64 ? 64 : _gc_root_cap * 2;
        _gc_roots = (Value**)realloc(_gc_roots, sizeof(Value*) * (size_t)_gc_root_cap);
    }
    _gc_roots[_gc_root_top++] = slot;
}

static inline void gc_push_upval_root(ObjUpvalue** slot) {
    if (_gc_upval_root_top >= _gc_upval_root_cap) {
        _gc_upval_root_cap = _gc_upval_root_cap < 64 ? 64 : _gc_upval_root_cap * 2;
        _gc_upval_roots = (ObjUpvalue***)realloc(_gc_upval_roots, sizeof(ObjUpvalue**) * (size_t)_gc_upval_root_cap);
    }
    _gc_upval_roots[_gc_upval_root_top++] = slot;
}

static inline void gc_register_class(ObjClass** slot) {
    if (_gc_class_root_top >= _gc_class_root_cap) {
        _gc_class_root_cap = _gc_class_root_cap < 16 ? 16 : _gc_class_root_cap * 2;
        _gc_class_roots = (ObjClass***)realloc(_gc_class_roots, sizeof(ObjClass**) * (size_t)_gc_class_root_cap);
    }
    _gc_class_roots[_gc_class_root_top++] = slot;
}

static inline void gc_push_temp(Obj* obj) {
    if (!obj) return;
    if (_gc_temp_top >= _gc_temp_cap) {
        _gc_temp_cap = _gc_temp_cap < 128 ? 128 : _gc_temp_cap * 2;
        _gc_temps = (Obj**)realloc(_gc_temps, sizeof(Obj*) * (size_t)_gc_temp_cap);
    }
    _gc_temps[_gc_temp_top++] = obj;
}

static inline Obj* val_as_obj(Value v) {
    switch (v.type) {
        case VAL_STRING:   return (Obj*)v.as.string;
        case VAL_LIST:     return (Obj*)v.as.list;
        case VAL_DICT:     return (Obj*)v.as.dict;
        case VAL_CLASS:    return (Obj*)v.as.klass;
        case VAL_INSTANCE: return (Obj*)v.as.instance;
        case VAL_METHOD:   return (Obj*)v.as.method;
        case VAL_CLOSURE:  return (Obj*)v.as.closure;
        default:           return NULL;
    }
}

static inline void gc_push_temp_val(Value v) {
    Obj* obj = val_as_obj(v);
    if (obj) gc_push_temp(obj);
}

static inline void gc_adjust_bytes(size_t old_bytes, size_t new_bytes) {
    if (new_bytes >= old_bytes) {
        _gc_bytes_allocated += (new_bytes - old_bytes);
    } else {
        size_t diff = old_bytes - new_bytes;
        _gc_bytes_allocated = (_gc_bytes_allocated > diff) ? (_gc_bytes_allocated - diff) : 0;
    }
}

/* Table helpers (forward declarations for GC free) */
static inline void table_init(Table* t) {
    t->count = 0;
    t->capacity = 0;
    t->entries = NULL;
    t->bucket_cap = 0;
    t->buckets = NULL;
}

static inline size_t table_mem_bytes(const Table* t) {
    size_t bytes = (size_t)t->capacity * sizeof(TableEntry) + (size_t)t->bucket_cap * sizeof(int);
    for (int i = 0; i < t->count; i++) {
        bytes += strlen(t->entries[i].key) + 1;
    }
    return bytes;
}

static inline void table_free(Table* t) {
    size_t bytes = table_mem_bytes(t);
    for (int i = 0; i < t->count; i++) {
        free(t->entries[i].key);
    }
    free(t->entries);
    free(t->buckets);
    gc_adjust_bytes(bytes, 0);
    table_init(t);
}

static inline void table_rebuild_buckets(Table* t, int new_cap) {
    size_t old_b = (size_t)t->bucket_cap * sizeof(int);
    size_t new_b = (size_t)new_cap * sizeof(int);
    int* buckets = (int*)malloc(new_b);
    for (int i = 0; i < new_cap; i++) buckets[i] = -1;
    uint32_t mask = (uint32_t)(new_cap - 1);
    for (int i = 0; i < t->count; i++) {
        uint32_t idx = t->entries[i].hash & mask;
        while (buckets[idx] != -1) {
            idx = (idx + 1) & mask;
        }
        buckets[idx] = i;
    }
    free(t->buckets);
    t->buckets = buckets;
    t->bucket_cap = new_cap;
    gc_adjust_bytes(old_b, new_b);
}

static inline bool table_get(const Table* t, const char* key, Value* out) {
    if (t->count == 0 || t->bucket_cap == 0) return false;
    uint32_t h = hash_cstr(key);
    uint32_t mask = (uint32_t)(t->bucket_cap - 1);
    uint32_t idx = h & mask;
    while (t->buckets[idx] != -1) {
        int eidx = t->buckets[idx];
        TableEntry* e = &t->entries[eidx];
        if (e->hash == h && strcmp(e->key, key) == 0) {
            if (out) *out = e->value;
            return true;
        }
        idx = (idx + 1) & mask;
    }
    return false;
}

static inline void table_set(Table* t, const char* key, Value val) {
    if (t->bucket_cap == 0) {
        table_rebuild_buckets(t, 16);
    } else if ((t->count + 1) * 4 >= t->bucket_cap * 3) {
        table_rebuild_buckets(t, t->bucket_cap * 2);
    }
    uint32_t h = hash_cstr(key);
    uint32_t mask = (uint32_t)(t->bucket_cap - 1);
    uint32_t idx = h & mask;
    while (t->buckets[idx] != -1) {
        int eidx = t->buckets[idx];
        TableEntry* e = &t->entries[eidx];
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
        gc_adjust_bytes((size_t)old_cap * sizeof(TableEntry), (size_t)new_cap * sizeof(TableEntry));
    }
    size_t klen = strlen(key) + 1;
    char* kcopy = (char*)malloc(klen);
    memcpy(kcopy, key, klen);
    gc_adjust_bytes(0, klen);

    int eidx = t->count++;
    t->entries[eidx].key = kcopy;
    t->entries[eidx].hash = h;
    t->entries[eidx].value = val;
    t->buckets[idx] = eidx;
}

/* MethodTable helpers */
static inline void mtable_init(MethodTable* t) {
    t->count = 0;
    t->capacity = 0;
    t->entries = NULL;
    t->bucket_cap = 0;
    t->buckets = NULL;
}

static inline size_t mtable_mem_bytes(const MethodTable* t) {
    size_t bytes = (size_t)t->capacity * sizeof(MethodEntry) + (size_t)t->bucket_cap * sizeof(int);
    for (int i = 0; i < t->count; i++) {
        bytes += strlen(t->entries[i].name) + 1;
    }
    return bytes;
}

static inline void mtable_free(MethodTable* t) {
    size_t bytes = mtable_mem_bytes(t);
    for (int i = 0; i < t->count; i++) {
        free(t->entries[i].name);
    }
    free(t->entries);
    free(t->buckets);
    gc_adjust_bytes(bytes, 0);
    mtable_init(t);
}

static inline void mtable_rebuild_buckets(MethodTable* t, int new_cap) {
    size_t old_b = (size_t)t->bucket_cap * sizeof(int);
    size_t new_b = (size_t)new_cap * sizeof(int);
    int* buckets = (int*)malloc(new_b);
    for (int i = 0; i < new_cap; i++) buckets[i] = -1;
    uint32_t mask = (uint32_t)(new_cap - 1);
    for (int i = 0; i < t->count; i++) {
        uint32_t idx = t->entries[i].hash & mask;
        while (buckets[idx] != -1) {
            idx = (idx + 1) & mask;
        }
        buckets[idx] = i;
    }
    free(t->buckets);
    t->buckets = buckets;
    t->bucket_cap = new_cap;
    gc_adjust_bytes(old_b, new_b);
}

static inline MethodFn mtable_get(const MethodTable* t, const char* name) {
    if (t->count == 0 || t->bucket_cap == 0) return NULL;
    uint32_t h = hash_cstr(name);
    uint32_t mask = (uint32_t)(t->bucket_cap - 1);
    uint32_t idx = h & mask;
    while (t->buckets[idx] != -1) {
        int eidx = t->buckets[idx];
        MethodEntry* e = &t->entries[eidx];
        if (e->hash == h && strcmp(e->name, name) == 0) {
            return e->fn;
        }
        idx = (idx + 1) & mask;
    }
    return NULL;
}

static inline void mtable_set(MethodTable* t, const char* name, MethodFn fn) {
    if (t->bucket_cap == 0) {
        mtable_rebuild_buckets(t, 16);
    } else if ((t->count + 1) * 4 >= t->bucket_cap * 3) {
        mtable_rebuild_buckets(t, t->bucket_cap * 2);
    }
    uint32_t h = hash_cstr(name);
    uint32_t mask = (uint32_t)(t->bucket_cap - 1);
    uint32_t idx = h & mask;
    while (t->buckets[idx] != -1) {
        int eidx = t->buckets[idx];
        MethodEntry* e = &t->entries[eidx];
        if (e->hash == h && strcmp(e->name, name) == 0) {
            e->fn = fn;
            return;
        }
        idx = (idx + 1) & mask;
    }
    if (t->count >= t->capacity) {
        int old_cap = t->capacity;
        int new_cap = old_cap < 8 ? 8 : old_cap * 2;
        t->entries = (MethodEntry*)realloc(t->entries, sizeof(MethodEntry) * (size_t)new_cap);
        t->capacity = new_cap;
        gc_adjust_bytes((size_t)old_cap * sizeof(MethodEntry), (size_t)new_cap * sizeof(MethodEntry));
    }
    size_t nlen = strlen(name) + 1;
    char* ncopy = (char*)malloc(nlen);
    memcpy(ncopy, name, nlen);
    gc_adjust_bytes(0, nlen);

    int eidx = t->count++;
    t->entries[eidx].name = ncopy;
    t->entries[eidx].hash = h;
    t->entries[eidx].fn = fn;
    t->buckets[idx] = eidx;
}

/* =========================================================================
 * Mark-and-Sweep Garbage Collector Implementation
 * ========================================================================= */

static inline void gc_mark_obj(Obj* obj) {
    if (!obj || obj->is_marked) return;
    obj->is_marked = true;
    if (_gc_gray_count >= _gc_gray_cap) {
        _gc_gray_cap = _gc_gray_cap < 64 ? 64 : _gc_gray_cap * 2;
        _gc_gray_stack = (Obj**)realloc(_gc_gray_stack, sizeof(Obj*) * (size_t)_gc_gray_cap);
    }
    _gc_gray_stack[_gc_gray_count++] = obj;
}

static inline void gc_mark_val(Value v) {
    Obj* obj = val_as_obj(v);
    if (obj) gc_mark_obj(obj);
}

static inline void gc_blacken_obj(Obj* obj) {
    switch (obj->type) {
        case OBJ_STRING:
            break;
        case OBJ_LIST: {
            ObjList* list = (ObjList*)obj;
            for (int i = 0; i < list->count; i++) {
                gc_mark_val(list->items[i]);
            }
            break;
        }
        case OBJ_DICT: {
            ObjDict* dict = (ObjDict*)obj;
            for (int i = 0; i < dict->table.count; i++) {
                gc_mark_val(dict->table.entries[i].value);
            }
            break;
        }
        case OBJ_CLASS: {
            ObjClass* klass = (ObjClass*)obj;
            if (klass->superclass) {
                gc_mark_obj((Obj*)klass->superclass);
            }
            break;
        }
        case OBJ_INSTANCE: {
            ObjInstance* inst = (ObjInstance*)obj;
            if (inst->klass) {
                gc_mark_obj((Obj*)inst->klass);
            }
            for (int i = 0; i < inst->fields.count; i++) {
                gc_mark_val(inst->fields.entries[i].value);
            }
            break;
        }
        case OBJ_METHOD: {
            ObjMethod* m = (ObjMethod*)obj;
            gc_mark_val(m->receiver);
            break;
        }
        case OBJ_UPVALUE: {
            ObjUpvalue* uv = (ObjUpvalue*)obj;
            gc_mark_val(uv->value);
            break;
        }
        case OBJ_CLOSURE: {
            ObjClosure* cl = (ObjClosure*)obj;
            for (int i = 0; i < cl->upvalue_count; i++) {
                if (cl->upvalues[i]) {
                    gc_mark_obj((Obj*)cl->upvalues[i]);
                }
            }
            break;
        }
    }
}

static inline void gc_free_obj(Obj* obj) {
    switch (obj->type) {
        case OBJ_STRING:
            break;
        case OBJ_LIST: {
            ObjList* list = (ObjList*)obj;
            gc_adjust_bytes((size_t)list->capacity * sizeof(Value), 0);
            free(list->items);
            break;
        }
        case OBJ_DICT: {
            ObjDict* dict = (ObjDict*)obj;
            table_free(&dict->table);
            break;
        }
        case OBJ_CLASS: {
            ObjClass* klass = (ObjClass*)obj;
            if (klass->name) {
                gc_adjust_bytes(strlen(klass->name) + 1, 0);
                free(klass->name);
            }
            mtable_free(&klass->methods);
            break;
        }
        case OBJ_INSTANCE: {
            ObjInstance* inst = (ObjInstance*)obj;
            table_free(&inst->fields);
            break;
        }
        case OBJ_METHOD:
            break;
        case OBJ_UPVALUE:
            break;
        case OBJ_CLOSURE: {
            ObjClosure* cl = (ObjClosure*)obj;
            if (cl->upvalues) {
                gc_adjust_bytes((size_t)cl->upvalue_count * sizeof(ObjUpvalue*), 0);
                free(cl->upvalues);
            }
            break;
        }
    }
    gc_adjust_bytes(obj->size, 0);
    free(obj);
}

static inline long long gc_collect(void) {
    if (_gc_in_collection) return 0;
    _gc_in_collection = true;

    size_t before_bytes = _gc_bytes_allocated;
    long long freed = 0;

    /* 1. Mark all roots */
    for (int i = 0; i < _gc_root_top; i++) {
        if (_gc_roots[i]) {
            gc_mark_val(*_gc_roots[i]);
        }
    }
    for (int i = 0; i < _gc_upval_root_top; i++) {
        if (_gc_upval_roots[i] && *_gc_upval_roots[i]) {
            gc_mark_obj((Obj*)(*_gc_upval_roots[i]));
        }
    }
    for (int i = 0; i < _gc_class_root_top; i++) {
        if (_gc_class_roots[i] && *_gc_class_roots[i]) {
            gc_mark_obj((Obj*)(*_gc_class_roots[i]));
        }
    }
    for (int i = 0; i < _gc_temp_top; i++) {
        if (_gc_temps[i]) {
            gc_mark_obj(_gc_temps[i]);
        }
    }
    gc_mark_val(_current_exception);

    /* 2. Trace gray worklist iteratively */
    while (_gc_gray_count > 0) {
        Obj* obj = _gc_gray_stack[--_gc_gray_count];
        gc_blacken_obj(obj);
    }

    /* 3. Sweep unmarked objects */
    Obj* prev = NULL;
    Obj* curr = _gc_objects;
    while (curr != NULL) {
        if (curr->is_marked) {
            curr->is_marked = false;
            prev = curr;
            curr = curr->next;
        } else {
            Obj* unreached = curr;
            curr = curr->next;
            if (prev != NULL) {
                prev->next = curr;
            } else {
                _gc_objects = curr;
            }
            gc_free_obj(unreached);
            _gc_live_objects--;
            _gc_total_freed++;
            freed++;
        }
    }

    _gc_collections++;
    size_t next = _gc_bytes_allocated * 2;
    _gc_next_gc = next < GC_INITIAL_THRESHOLD ? GC_INITIAL_THRESHOLD : next;

    if (_gc_debug) {
        fprintf(stderr, "[GC] collect #%lld: freed %lld objs, %zu -> %zu bytes (next: %zu)\n",
                _gc_collections, freed, before_bytes, _gc_bytes_allocated, _gc_next_gc);
    }

    _gc_in_collection = false;
    return freed;
}

static inline Obj* gc_alloc(size_t size, ObjType type) {
    if (_gc_stress || (_gc_bytes_allocated + size > _gc_next_gc)) {
        gc_collect();
    }
    Obj* obj = (Obj*)malloc(size);
    if (!obj) {
        fprintf(stderr, "Fatal: out of memory allocating %zu bytes\n", size);
        exit(1);
    }
    obj->type = type;
    obj->is_marked = false;
    obj->size = size;
    obj->next = _gc_objects;
    _gc_objects = obj;
    _gc_bytes_allocated += size;
    _gc_total_allocations++;
    _gc_live_objects++;
    gc_push_temp(obj);
    return obj;
}

static inline void gc_shutdown(void) {
    Obj* curr = _gc_objects;
    while (curr != NULL) {
        Obj* next = curr->next;
        gc_free_obj(curr);
        curr = next;
    }
    _gc_objects = NULL;
    _gc_live_objects = 0;
    free(_gc_roots);
    free(_gc_upval_roots);
    free(_gc_class_roots);
    free(_gc_temps);
    free(_gc_gray_stack);
    _gc_roots = NULL;
    _gc_upval_roots = NULL;
    _gc_class_roots = NULL;
    _gc_temps = NULL;
    _gc_gray_stack = NULL;
    _gc_root_top = _gc_root_cap = 0;
    _gc_upval_root_top = _gc_upval_root_cap = 0;
    _gc_class_root_top = _gc_class_root_cap = 0;
    _gc_temp_top = _gc_temp_cap = 0;
    _gc_gray_count = _gc_gray_cap = 0;
}

/* =========================================================================
 * Value Constructors
 * ========================================================================= */

static inline Value val_nil(void) {
    Value v;
    v.type = VAL_NIL;
    v.as.integer = 0;
    return v;
}

static inline Value val_bool(bool b) {
    Value v;
    v.type = VAL_BOOL;
    v.as.boolean = b;
    return v;
}

static inline Value val_int_val(long long n) {
    Value v;
    v.type = VAL_INT;
    v.as.integer = n;
    return v;
}

static inline Value val_number(double n) {
    Value v;
    v.type = VAL_NUMBER;
    v.as.number = n;
    return v;
}

static inline Value val_string(const char* s) {
    if (!s) s = "";
    int len = (int)strlen(s);
    ObjString* str = (ObjString*)gc_alloc(sizeof(ObjString) + (size_t)len + 1, OBJ_STRING);
    str->length = len;
    str->hash = hash_cstr(s);
    memcpy(str->chars, s, (size_t)len + 1);
    Value v;
    v.type = VAL_STRING;
    v.as.string = str;
    return v;
}

static inline Value val_function(FunctionFn fn) {
    Value v;
    v.type = VAL_FUNCTION;
    v.as.function = fn;
    return v;
}

static inline ObjUpvalue* val_make_upvalue(Value initial) {
    gc_push_temp_val(initial);
    ObjUpvalue* uv = (ObjUpvalue*)gc_alloc(sizeof(ObjUpvalue), OBJ_UPVALUE);
    uv->value = initial;
    return uv;
}

static inline Value val_make_closure(ClosureFn fn, int upvalue_count, ObjUpvalue** upvalues) {
    ObjClosure* cl = (ObjClosure*)gc_alloc(sizeof(ObjClosure), OBJ_CLOSURE);
    cl->fn = fn;
    cl->upvalue_count = upvalue_count;
    if (upvalue_count > 0) {
        size_t bytes = (size_t)upvalue_count * sizeof(ObjUpvalue*);
        cl->upvalues = (ObjUpvalue**)malloc(bytes);
        gc_adjust_bytes(0, bytes);
        for (int i = 0; i < upvalue_count; i++) {
            cl->upvalues[i] = upvalues[i];
        }
    } else {
        cl->upvalues = NULL;
    }
    Value v;
    v.type = VAL_CLOSURE;
    v.as.closure = cl;
    return v;
}

static inline bool is_numeric(Value v) {
    return v.type == VAL_INT || v.type == VAL_NUMBER;
}

static inline double as_double(Value v) {
    if (v.type == VAL_INT) return (double)v.as.integer;
    if (v.type == VAL_NUMBER) return v.as.number;
    return 0.0;
}

static inline bool val_is_truthy(Value v) {
    switch (v.type) {
        case VAL_NIL: return false;
        case VAL_BOOL: return v.as.boolean;
        case VAL_INT: return v.as.integer != 0;
        case VAL_NUMBER: return v.as.number != 0.0;
        case VAL_STRING: return v.as.string->length > 0;
        default: return true;
    }
}

/* =========================================================================
 * String Formatting & Printing
 * ========================================================================= */

static inline char* val_to_cstr_depth(Value v, int depth) {
    char buffer[256];
    switch (v.type) {
        case VAL_NIL:
            return strdup("nil");
        case VAL_BOOL:
            return strdup(v.as.boolean ? "true" : "false");
        case VAL_INT:
            snprintf(buffer, sizeof(buffer), "%lld", v.as.integer);
            return strdup(buffer);
        case VAL_NUMBER: {
            double n = v.as.number;
            if (n == (long long)n) {
                snprintf(buffer, sizeof(buffer), "%.1f", n);
            } else {
                snprintf(buffer, sizeof(buffer), "%g", n);
            }
            return strdup(buffer);
        }
        case VAL_STRING:
            return strdup(v.as.string->chars);
        case VAL_LIST: {
            if (depth > 16) return strdup("[...]");
            ObjList* l = v.as.list;
            size_t cap = 64;
            size_t len = 0;
            char* out = (char*)malloc(cap);
            out[len++] = '[';
            for (int i = 0; i < l->count; i++) {
                if (i > 0) {
                    if (len + 3 >= cap) { cap *= 2; out = (char*)realloc(out, cap); }
                    out[len++] = ',';
                    out[len++] = ' ';
                }
                char* elem = val_to_cstr_depth(l->items[i], depth + 1);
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
        case VAL_DICT: {
            if (depth > 16) return strdup("{...}");
            ObjDict* d = v.as.dict;
            size_t cap = 64;
            size_t len = 0;
            char* out = (char*)malloc(cap);
            out[len++] = '{';
            for (int i = 0; i < d->table.count; i++) {
                if (i > 0) {
                    if (len + 3 >= cap) { cap *= 2; out = (char*)realloc(out, cap); }
                    out[len++] = ',';
                    out[len++] = ' ';
                }
                const char* k = d->table.entries[i].key;
                char* vs = val_to_cstr_depth(d->table.entries[i].value, depth + 1);
                size_t needed = strlen(k) + strlen(vs) + 8;
                while (len + needed >= cap) { cap *= 2; out = (char*)realloc(out, cap); }
                len += (size_t)snprintf(out + len, cap - len, "\"%s\": %s", k, vs);
                free(vs);
            }
            out[len++] = '}';
            out[len] = '\0';
            return out;
        }
        case VAL_CLASS:
            snprintf(buffer, sizeof(buffer), "<class %s>", v.as.klass->name);
            return strdup(buffer);
        case VAL_INSTANCE:
            snprintf(buffer, sizeof(buffer), "<instance %s>", v.as.instance->klass->name);
            return strdup(buffer);
        case VAL_METHOD:
            return strdup("<bound method>");
        case VAL_FUNCTION:
        case VAL_CLOSURE:
            return strdup("<function>");
        default:
            return strdup("<object>");
    }
}

static inline char* val_to_cstr(Value v) {
    return val_to_cstr_depth(v, 0);
}

static inline void val_print_raw_depth(Value v, int depth) {
    switch (v.type) {
        case VAL_NIL:
            printf("nil");
            break;
        case VAL_BOOL:
            printf(v.as.boolean ? "true" : "false");
            break;
        case VAL_INT:
            printf("%lld", v.as.integer);
            break;
        case VAL_NUMBER: {
            double n = v.as.number;
            if (n == (long long)n) {
                printf("%.1f", n);
            } else {
                printf("%g", n);
            }
            break;
        }
        case VAL_STRING:
            printf("%s", v.as.string->chars);
            break;
        case VAL_LIST: {
            if (depth > 16) {
                printf("[...]");
                break;
            }
            printf("[");
            for (int i = 0; i < v.as.list->count; i++) {
                if (i > 0) printf(", ");
                val_print_raw_depth(v.as.list->items[i], depth + 1);
            }
            printf("]");
            break;
        }
        case VAL_DICT: {
            if (depth > 16) {
                printf("{...}");
                break;
            }
            printf("{");
            for (int i = 0; i < v.as.dict->table.count; i++) {
                if (i > 0) printf(", ");
                printf("\"%s\": ", v.as.dict->table.entries[i].key);
                val_print_raw_depth(v.as.dict->table.entries[i].value, depth + 1);
            }
            printf("}");
            break;
        }
        case VAL_CLASS:
            printf("<class %s>", v.as.klass->name);
            break;
        case VAL_INSTANCE:
            printf("<instance %s>", v.as.instance->klass->name);
            break;
        case VAL_METHOD:
            printf("<bound method>");
            break;
        case VAL_FUNCTION:
        case VAL_CLOSURE:
            printf("<function>");
            break;
    }
}

static inline void val_print_raw(Value v) {
    val_print_raw_depth(v, 0);
}

static inline Value val_print(Value v) {
    val_print_raw(v);
    printf("\n");
    return val_nil();
}

/* =========================================================================
 * Exception Handling (setjmp / longjmp stack with GC unwinding)
 * ========================================================================= */

static inline void val_throw(Value err) {
    _current_exception = err;
    if (_exc_top > 0) {
        _exc_top--;
        _gc_root_top = _exc_stack[_exc_top].gc_root_top;
        _gc_upval_root_top = _exc_stack[_exc_top].gc_upval_root_top;
        _gc_temp_top = _exc_stack[_exc_top].gc_temp_top;
        longjmp(_exc_stack[_exc_top].env, 1);
    }
    fprintf(stderr, "Uncaught exception: ");
    val_print_raw(err);
    fprintf(stderr, "\n");
    exit(1);
}

/* =========================================================================
 * Operators
 * ========================================================================= */

static inline Value val_add(Value a, Value b) {
    if (a.type == VAL_INT && b.type == VAL_INT) {
        return val_int_val(a.as.integer + b.as.integer);
    }
    if (is_numeric(a) && is_numeric(b)) {
        return val_number(as_double(a) + as_double(b));
    }
    if (a.type == VAL_STRING || b.type == VAL_STRING) {
        char* sa = val_to_cstr(a);
        char* sb = val_to_cstr(b);
        size_t len = strlen(sa) + strlen(sb);
        char* res = (char*)malloc(len + 1);
        strcpy(res, sa);
        strcat(res, sb);
        free(sa);
        free(sb);
        Value result = val_string(res);
        free(res);
        return result;
    }
    return val_int_val(0);
}

static inline Value val_sub(Value a, Value b) {
    if (a.type == VAL_INT && b.type == VAL_INT) {
        return val_int_val(a.as.integer - b.as.integer);
    }
    return val_number(as_double(a) - as_double(b));
}

static inline Value val_mul(Value a, Value b) {
    if (a.type == VAL_STRING && is_numeric(b)) {
        int times = (int)as_double(b);
        if (times <= 0) return val_string("");
        int slen = a.as.string->length;
        char* res = (char*)malloc((size_t)slen * (size_t)times + 1);
        res[0] = '\0';
        for (int i = 0; i < times; i++) {
            memcpy(res + (size_t)i * (size_t)slen, a.as.string->chars, (size_t)slen);
        }
        res[(size_t)slen * (size_t)times] = '\0';
        Value v = val_string(res);
        free(res);
        return v;
    }
    if (a.type == VAL_INT && b.type == VAL_INT) {
        return val_int_val(a.as.integer * b.as.integer);
    }
    return val_number(as_double(a) * as_double(b));
}

static inline Value val_div(Value a, Value b) {
    double db = as_double(b);
    if (db == 0.0) {
        val_throw(val_string("Division by zero"));
    }
    return val_number(as_double(a) / db);
}

static inline Value val_mod(Value a, Value b) {
    if (a.type == VAL_INT && b.type == VAL_INT) {
        if (b.as.integer == 0) {
            val_throw(val_string("Modulo by zero"));
        }
        return val_int_val(a.as.integer % b.as.integer);
    }
    double db = as_double(b);
    if (db == 0.0) {
        val_throw(val_string("Modulo by zero"));
    }
    return val_number(fmod(as_double(a), db));
}

static inline Value val_negate(Value a) {
    if (a.type == VAL_INT) return val_int_val(-a.as.integer);
    return val_number(-as_double(a));
}

static inline Value val_not(Value a) {
    return val_bool(!val_is_truthy(a));
}

static inline Value val_equal(Value a, Value b) {
    if (a.type == VAL_INT && b.type == VAL_INT) {
        return val_bool(a.as.integer == b.as.integer);
    }
    if (is_numeric(a) && is_numeric(b)) {
        return val_bool(as_double(a) == as_double(b));
    }
    if (a.type != b.type) {
        return val_bool(false);
    }
    switch (a.type) {
        case VAL_NIL: return val_bool(true);
        case VAL_BOOL: return val_bool(a.as.boolean == b.as.boolean);
        case VAL_STRING:
            return val_bool(a.as.string->length == b.as.string->length &&
                            a.as.string->hash == b.as.string->hash &&
                            strcmp(a.as.string->chars, b.as.string->chars) == 0);
        case VAL_LIST: return val_bool(a.as.list == b.as.list);
        case VAL_DICT: return val_bool(a.as.dict == b.as.dict);
        case VAL_CLASS: return val_bool(a.as.klass == b.as.klass);
        case VAL_INSTANCE: return val_bool(a.as.instance == b.as.instance);
        case VAL_METHOD: return val_bool(a.as.method == b.as.method);
        case VAL_FUNCTION: return val_bool(a.as.function == b.as.function);
        case VAL_CLOSURE: return val_bool(a.as.closure == b.as.closure);
        default: return val_bool(false);
    }
}

static inline Value val_not_equal(Value a, Value b) {
    Value eq = val_equal(a, b);
    return val_bool(!eq.as.boolean);
}

static inline Value val_less(Value a, Value b) {
    if (a.type == VAL_INT && b.type == VAL_INT) {
        return val_bool(a.as.integer < b.as.integer);
    }
    if (is_numeric(a) && is_numeric(b)) {
        return val_bool(as_double(a) < as_double(b));
    }
    if (a.type == VAL_STRING && b.type == VAL_STRING) {
        return val_bool(strcmp(a.as.string->chars, b.as.string->chars) < 0);
    }
    return val_bool(false);
}

static inline Value val_less_equal(Value a, Value b) {
    if (a.type == VAL_INT && b.type == VAL_INT) {
        return val_bool(a.as.integer <= b.as.integer);
    }
    if (is_numeric(a) && is_numeric(b)) {
        return val_bool(as_double(a) <= as_double(b));
    }
    if (a.type == VAL_STRING && b.type == VAL_STRING) {
        return val_bool(strcmp(a.as.string->chars, b.as.string->chars) <= 0);
    }
    return val_bool(false);
}

static inline Value val_greater(Value a, Value b) {
    if (a.type == VAL_INT && b.type == VAL_INT) {
        return val_bool(a.as.integer > b.as.integer);
    }
    if (is_numeric(a) && is_numeric(b)) {
        return val_bool(as_double(a) > as_double(b));
    }
    if (a.type == VAL_STRING && b.type == VAL_STRING) {
        return val_bool(strcmp(a.as.string->chars, b.as.string->chars) > 0);
    }
    return val_bool(false);
}

static inline Value val_greater_equal(Value a, Value b) {
    if (a.type == VAL_INT && b.type == VAL_INT) {
        return val_bool(a.as.integer >= b.as.integer);
    }
    if (is_numeric(a) && is_numeric(b)) {
        return val_bool(as_double(a) >= as_double(b));
    }
    if (a.type == VAL_STRING && b.type == VAL_STRING) {
        return val_bool(strcmp(a.as.string->chars, b.as.string->chars) >= 0);
    }
    return val_bool(false);
}

/* =========================================================================
 * Lists & Dictionaries
 * ========================================================================= */

static inline Value val_make_list(int count, Value* items) {
    ObjList* list = (ObjList*)gc_alloc(sizeof(ObjList), OBJ_LIST);
    list->count = count;
    list->capacity = count < 8 ? 8 : count * 2;
    size_t bytes = sizeof(Value) * (size_t)list->capacity;
    list->items = (Value*)malloc(bytes);
    gc_adjust_bytes(0, bytes);
    for (int i = 0; i < count; i++) {
        list->items[i] = items[i];
    }
    Value v;
    v.type = VAL_LIST;
    v.as.list = list;
    return v;
}

static inline Value val_append(Value list, Value elem) {
    if (list.type != VAL_LIST) return val_nil();
    ObjList* l = list.as.list;
    if (l->count >= l->capacity) {
        int old_cap = l->capacity;
        int new_cap = old_cap < 8 ? 8 : old_cap * 2;
        l->items = (Value*)realloc(l->items, sizeof(Value) * (size_t)new_cap);
        l->capacity = new_cap;
        gc_adjust_bytes(sizeof(Value) * (size_t)old_cap, sizeof(Value) * (size_t)new_cap);
    }
    l->items[l->count++] = elem;
    return val_nil();
}

static inline Value val_pop(Value list) {
    if (list.type != VAL_LIST) return val_nil();
    ObjList* l = list.as.list;
    if (l->count == 0) return val_nil();
    Value popped = l->items[--l->count];
    gc_push_temp_val(popped);
    return popped;
}

static inline Value val_make_dict(int count, const char** keys, Value* values) {
    ObjDict* dict = (ObjDict*)gc_alloc(sizeof(ObjDict), OBJ_DICT);
    table_init(&dict->table);
    for (int i = 0; i < count; i++) {
        table_set(&dict->table, keys[i], values[i]);
    }
    Value v;
    v.type = VAL_DICT;
    v.as.dict = dict;
    return v;
}

static inline Value val_get_index(Value target, Value index) {
    if (target.type == VAL_LIST) {
        int idx = (int)as_double(index);
        ObjList* l = target.as.list;
        if (idx < 0) idx = l->count + idx;
        if (idx >= 0 && idx < l->count) {
            Value res = l->items[idx];
            gc_push_temp_val(res);
            return res;
        }
        return val_nil();
    }
    if (target.type == VAL_DICT && index.type == VAL_STRING) {
        Value res;
        if (table_get(&target.as.dict->table, index.as.string->chars, &res)) {
            gc_push_temp_val(res);
            return res;
        }
        return val_nil();
    }
    if (target.type == VAL_STRING && is_numeric(index)) {
        int idx = (int)as_double(index);
        ObjString* s = target.as.string;
        if (idx < 0) idx = s->length + idx;
        if (idx >= 0 && idx < s->length) {
            char buf[2] = { s->chars[idx], '\0' };
            return val_string(buf);
        }
        return val_nil();
    }
    return val_nil();
}

static inline Value val_set_index(Value target, Value index, Value val) {
    if (target.type == VAL_LIST) {
        int idx = (int)as_double(index);
        ObjList* l = target.as.list;
        if (idx < 0) idx = l->count + idx;
        if (idx >= 0 && idx < l->count) {
            l->items[idx] = val;
        }
        return val;
    }
    if (target.type == VAL_DICT && index.type == VAL_STRING) {
        table_set(&target.as.dict->table, index.as.string->chars, val);
        return val;
    }
    return val;
}

/* =========================================================================
 * Built-ins & GC Introspection
 * ========================================================================= */

static inline Value val_len(Value v) {
    if (v.type == VAL_LIST) return val_int_val(v.as.list->count);
    if (v.type == VAL_STRING) return val_int_val(v.as.string->length);
    if (v.type == VAL_DICT) return val_int_val(v.as.dict->table.count);
    return val_int_val(0);
}

static inline Value val_keys(Value dict) {
    if (dict.type != VAL_DICT) return val_make_list(0, NULL);
    int rm = _gc_root_top;
    gc_push_root(&dict);
    Value res = val_make_list(0, NULL);
    gc_push_root(&res);
    int count = dict.as.dict->table.count;
    for (int i = 0; i < count; i++) {
        int tm = _gc_temp_top;
        Value k = val_string(dict.as.dict->table.entries[i].key);
        val_append(res, k);
        _gc_temp_top = tm;
    }
    _gc_root_top = rm;
    gc_push_temp_val(res);
    return res;
}

static inline Value val_values(Value dict) {
    if (dict.type != VAL_DICT) return val_make_list(0, NULL);
    int rm = _gc_root_top;
    gc_push_root(&dict);
    Value res = val_make_list(0, NULL);
    gc_push_root(&res);
    int count = dict.as.dict->table.count;
    for (int i = 0; i < count; i++) {
        val_append(res, dict.as.dict->table.entries[i].value);
    }
    _gc_root_top = rm;
    gc_push_temp_val(res);
    return res;
}

static inline Value val_gc(void) {
    long long freed = gc_collect();
    return val_int_val(freed);
}

static inline Value val_gc_stats(void) {
    long long live = _gc_live_objects;
    long long bytes = (long long)_gc_bytes_allocated;
    long long next_gc = (long long)_gc_next_gc;
    long long collections = _gc_collections;
    long long allocs = _gc_total_allocations;
    long long freed = _gc_total_freed;

    const char* keys[6] = {
        "live_objects",
        "bytes_allocated",
        "next_gc",
        "collections",
        "total_allocations",
        "total_freed"
    };
    Value vals[6] = {
        val_int_val(live),
        val_int_val(bytes),
        val_int_val(next_gc),
        val_int_val(collections),
        val_int_val(allocs),
        val_int_val(freed)
    };
    return val_make_dict(6, keys, vals);
}

static inline Value val_str(Value v) {
    char* s = val_to_cstr(v);
    Value res = val_string(s);
    free(s);
    return res;
}

static inline Value val_int(Value v) {
    if (v.type == VAL_INT) return v;
    if (v.type == VAL_NUMBER) return val_int_val((long long)v.as.number);
    if (v.type == VAL_STRING) return val_int_val(atoll(v.as.string->chars));
    if (v.type == VAL_BOOL) return val_int_val(v.as.boolean ? 1 : 0);
    return val_int_val(0);
}

static inline Value val_float(Value v) {
    if (v.type == VAL_NUMBER) return v;
    if (v.type == VAL_INT) return val_number((double)v.as.integer);
    if (v.type == VAL_STRING) return val_number(atof(v.as.string->chars));
    if (v.type == VAL_BOOL) return val_number(v.as.boolean ? 1.0 : 0.0);
    return val_number(0.0);
}

static inline Value val_type_name(Value v) {
    switch (v.type) {
        case VAL_NIL: return val_string("nil");
        case VAL_BOOL: return val_string("bool");
        case VAL_INT:
        case VAL_NUMBER: return val_string("number");
        case VAL_STRING: return val_string("string");
        case VAL_LIST: return val_string("list");
        case VAL_DICT: return val_string("dict");
        case VAL_CLASS: return val_string("class");
        case VAL_INSTANCE: return val_string("instance");
        case VAL_METHOD: return val_string("method");
        case VAL_FUNCTION:
        case VAL_CLOSURE: return val_string("function");
        default: return val_string("object");
    }
}

static inline Value val_clock(void) {
    return val_number((double)clock() / CLOCKS_PER_SEC);
}

/* Math functions */
static inline Value val_abs(Value v) {
    if (v.type == VAL_INT) return val_int_val(llabs(v.as.integer));
    return val_number(fabs(as_double(v)));
}

static inline Value val_sqrt(Value v) {
    return val_number(sqrt(as_double(v)));
}

static inline Value val_min(Value a, Value b) {
    if (a.type == VAL_INT && b.type == VAL_INT) {
        return val_int_val(a.as.integer < b.as.integer ? a.as.integer : b.as.integer);
    }
    return val_number(as_double(a) < as_double(b) ? as_double(a) : as_double(b));
}

static inline Value val_max(Value a, Value b) {
    if (a.type == VAL_INT && b.type == VAL_INT) {
        return val_int_val(a.as.integer > b.as.integer ? a.as.integer : b.as.integer);
    }
    return val_number(as_double(a) > as_double(b) ? as_double(a) : as_double(b));
}

/* File I/O */
static inline Value val_read_file(Value path) {
    if (path.type != VAL_STRING) return val_nil();
    FILE* f = fopen(path.as.string->chars, "rb");
    if (!f) return val_nil();
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* buf = (char*)malloc((size_t)size + 1);
    size_t nread = fread(buf, 1, (size_t)size, f);
    buf[nread] = '\0';
    fclose(f);
    Value res = val_string(buf);
    free(buf);
    return res;
}

static inline Value val_write_file(Value path, Value content) {
    if (path.type != VAL_STRING) return val_bool(false);
    FILE* f = fopen(path.as.string->chars, "wb");
    if (!f) return val_bool(false);
    char* text = val_to_cstr(content);
    fputs(text, f);
    free(text);
    fclose(f);
    return val_bool(true);
}

static inline Value val_remove_file(Value path) {
    if (path.type != VAL_STRING) return val_bool(false);
    return val_bool(remove(path.as.string->chars) == 0);
}

/* =========================================================================
 * Classes, Objects & Dynamic Dispatch
 * ========================================================================= */

static inline Value val_make_class(const char* name, ObjClass* superclass) {
    ObjClass* k = (ObjClass*)gc_alloc(sizeof(ObjClass), OBJ_CLASS);
    size_t nlen = strlen(name) + 1;
    k->name = (char*)malloc(nlen);
    memcpy(k->name, name, nlen);
    gc_adjust_bytes(0, nlen);
    k->superclass = superclass;
    mtable_init(&k->methods);
    Value v;
    v.type = VAL_CLASS;
    v.as.klass = k;
    return v;
}

static inline void val_class_add_method(ObjClass* k, const char* name, MethodFn fn) {
    mtable_set(&k->methods, name, fn);
}

static inline MethodFn val_class_find_method(ObjClass* k, const char* name) {
    ObjClass* curr = k;
    while (curr) {
        MethodFn fn = mtable_get(&curr->methods, name);
        if (fn) return fn;
        curr = curr->superclass;
    }
    return NULL;
}

static inline Value val_instantiate(ObjClass* k, int arg_count, Value* args) {
    ObjInstance* inst = (ObjInstance*)gc_alloc(sizeof(ObjInstance), OBJ_INSTANCE);
    inst->klass = k;
    table_init(&inst->fields);
    Value v;
    v.type = VAL_INSTANCE;
    v.as.instance = inst;

    MethodFn init_fn = val_class_find_method(k, "init");
    if (init_fn) {
        int rm = _gc_root_top;
        int tm = _gc_temp_top;
        gc_push_root(&v);
        init_fn(v, arg_count, args);
        _gc_root_top = rm;
        _gc_temp_top = tm;
        gc_push_temp_val(v);
    }
    return v;
}

static inline Value val_get_property(Value target, const char* prop) {
    if (target.type != VAL_INSTANCE) return val_nil();
    ObjInstance* inst = target.as.instance;
    Value found;
    if (table_get(&inst->fields, prop, &found)) {
        gc_push_temp_val(found);
        return found;
    }
    MethodFn fn = val_class_find_method(inst->klass, prop);
    if (fn) {
        gc_push_temp_val(target);
        ObjMethod* m = (ObjMethod*)gc_alloc(sizeof(ObjMethod), OBJ_METHOD);
        m->receiver = target;
        m->fn = fn;
        Value res;
        res.type = VAL_METHOD;
        res.as.method = m;
        return res;
    }
    return val_nil();
}

static inline Value val_set_property(Value target, const char* prop, Value val) {
    if (target.type != VAL_INSTANCE) return val;
    table_set(&target.as.instance->fields, prop, val);
    return val;
}

static inline Value val_call(Value callee, int arg_count, Value* args);

static inline Value val_call_method(Value target, const char* prop, int arg_count, Value* args) {
    if (target.type == VAL_METHOD) {
        return target.as.method->fn(target.as.method->receiver, arg_count, args);
    }
    if (target.type == VAL_INSTANCE) {
        /* Field holding a callable takes precedence if present */
        Value field_val;
        if (table_get(&target.as.instance->fields, prop, &field_val)) {
            return val_call(field_val, arg_count, args);
        }
        MethodFn fn = val_class_find_method(target.as.instance->klass, prop);
        if (fn) {
            return fn(target, arg_count, args);
        }
    }
    return val_nil();
}

static inline Value val_call(Value callee, int arg_count, Value* args) {
    if (callee.type == VAL_CLOSURE && callee.as.closure && callee.as.closure->fn) {
        int rm = _gc_root_top;
        gc_push_root(&callee);
        Value res = callee.as.closure->fn(callee.as.closure->upvalues, arg_count, args);
        _gc_root_top = rm;
        gc_push_temp_val(res);
        return res;
    }
    if (callee.type == VAL_FUNCTION && callee.as.function) {
        return callee.as.function(arg_count, args);
    }
    if (callee.type == VAL_METHOD && callee.as.method) {
        int rm = _gc_root_top;
        gc_push_root(&callee);
        Value res = callee.as.method->fn(callee.as.method->receiver, arg_count, args);
        _gc_root_top = rm;
        gc_push_temp_val(res);
        return res;
    }
    if (callee.type == VAL_CLASS && callee.as.klass) {
        return val_instantiate(callee.as.klass, arg_count, args);
    }
    val_throw(val_string("Can only call functions"));
    return val_nil();
}

/* =========================================================================
 * Higher-Order Built-ins (GC-safe across user callbacks)
 * ========================================================================= */

static inline Value val_map(Value arg1, Value arg2) {
    Value fn = arg1;
    Value seq = arg2;
    if ((arg1.type == VAL_LIST || arg1.type == VAL_STRING) && (arg2.type != VAL_LIST && arg2.type != VAL_STRING)) {
        seq = arg1;
        fn = arg2;
    }
    int rm = _gc_root_top;
    int tm = _gc_temp_top;
    gc_push_root(&fn);
    gc_push_root(&seq);
    Value res = val_make_list(0, NULL);
    gc_push_root(&res);
    Value item = val_nil();
    gc_push_root(&item);

    int len = (int)val_len(seq).as.integer;
    for (int i = 0; i < len; i++) {
        int iter_tm = _gc_temp_top;
        item = val_get_index(seq, val_int_val(i));
        Value args[1] = { item };
        Value mapped = val_call(fn, 1, args);
        val_append(res, mapped);
        _gc_temp_top = iter_tm;
    }

    _gc_root_top = rm;
    _gc_temp_top = tm;
    gc_push_temp_val(res);
    return res;
}

static inline Value val_filter(Value arg1, Value arg2) {
    Value fn = arg1;
    Value seq = arg2;
    if ((arg1.type == VAL_LIST || arg1.type == VAL_STRING) && (arg2.type != VAL_LIST && arg2.type != VAL_STRING)) {
        seq = arg1;
        fn = arg2;
    }
    int rm = _gc_root_top;
    int tm = _gc_temp_top;
    gc_push_root(&fn);
    gc_push_root(&seq);
    Value res = val_make_list(0, NULL);
    gc_push_root(&res);
    Value item = val_nil();
    gc_push_root(&item);

    int len = (int)val_len(seq).as.integer;
    for (int i = 0; i < len; i++) {
        int iter_tm = _gc_temp_top;
        item = val_get_index(seq, val_int_val(i));
        Value args[1] = { item };
        if (val_is_truthy(val_call(fn, 1, args))) {
            val_append(res, item);
        }
        _gc_temp_top = iter_tm;
    }

    _gc_root_top = rm;
    _gc_temp_top = tm;
    gc_push_temp_val(res);
    return res;
}

static inline Value val_reduce(Value arg1, Value arg2, bool has_init, Value initial) {
    Value fn = arg1;
    Value seq = arg2;
    if ((arg1.type == VAL_LIST || arg1.type == VAL_STRING) && (arg2.type != VAL_LIST && arg2.type != VAL_STRING)) {
        seq = arg1;
        fn = arg2;
    }
    int rm = _gc_root_top;
    int tm = _gc_temp_top;
    gc_push_root(&fn);
    gc_push_root(&seq);
    Value acc = val_nil();
    gc_push_root(&acc);
    Value item = val_nil();
    gc_push_root(&item);

    int len = (int)val_len(seq).as.integer;
    int start_idx = 0;
    if (has_init) {
        acc = initial;
        start_idx = 0;
    } else {
        if (len == 0) {
            _gc_root_top = rm;
            _gc_temp_top = tm;
            val_throw(val_string("reduce() of empty sequence with no initial value"));
            return val_nil();
        }
        acc = val_get_index(seq, val_int_val(0));
        start_idx = 1;
    }
    for (int i = start_idx; i < len; i++) {
        int iter_tm = _gc_temp_top;
        item = val_get_index(seq, val_int_val(i));
        Value args[2] = { acc, item };
        acc = val_call(fn, 2, args);
        _gc_temp_top = iter_tm;
    }

    _gc_root_top = rm;
    _gc_temp_top = tm;
    gc_push_temp_val(acc);
    return acc;
}

#endif // SIMPLE_RUNTIME_H
