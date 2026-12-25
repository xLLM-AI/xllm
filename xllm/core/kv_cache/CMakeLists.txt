include(cc_library)

# Allocator and transfer adapters share these narrow resource contracts.
cc_library(
  NAME
    kv_cache_memory_interfaces
  HDRS
    storage/kv_cache_mapping_plan.h
    storage/vmm_kv_page_allocator.h
    storage/kv_cache_page_budget.h
    storage/kv_cache_page_mapper.h
    storage/kv_tensor_allocator.h
    layout/kv_cache_tensor_role.h
    layout/vmm_kv_offsets.h
    transfer/vmm_kv_transfer_provider.h
  DEPS
    :vmm_kv_page_state
    :vmm_kv_page_layout
    torch
)

add_subdirectory(layout)
add_subdirectory(block)
add_subdirectory(storage)
add_subdirectory(events)
add_subdirectory(prefix)
add_subdirectory(transfer)
add_subdirectory(connector)
add_subdirectory(manager)
