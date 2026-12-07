include(cc_test)

cc_test(
  NAME
    cache_layout_builder_test
  CPU_ONLY
  SRCS
    cache_layout_builder_test.cpp
  DEPS
    :kv_cache
    :common_layers
    GTest::gtest_main
)
target_link_libraries(cache_layout_builder_test
                      PUBLIC
                      Python::Python
                      $<$<BOOL:${USE_NPU}>:ascendcl>
                      $<$<BOOL:${USE_NPU}>:hccl>
                      $<$<BOOL:${USE_NPU}>:c_sec>
                      $<$<BOOL:${USE_NPU}>:nnopbase>)

cc_test(
  NAME
    linear_state_restore_test
  CPU_ONLY
  SRCS
    linear_state_restore_test.cpp
  DEPS
    :linear_state_restore
    :kv_cache_block
    :static_kv_tensor_allocator
    GTest::gtest_main
)
target_link_libraries(linear_state_restore_test PUBLIC Python::Python)

cc_test(
  CPU_ONLY
  NAME
    static_kv_tensor_allocator_test
  SRCS
    static_kv_tensor_allocator_test.cpp
  DEPS
    :static_kv_tensor_allocator
    :kv_cache_block
    GTest::gtest_main
    glog::glog
)


cc_test(
  DISCOVER_TESTS
  NAME
    kv_cache_test
  SRCS
    kv_cache_test.cpp
  DEPS
    :kv_cache
    :kv_cache_estimation
    :static_kv_tensor_allocator
    GTest::gtest_main
)
target_link_libraries(kv_cache_test
                      PUBLIC
                      Python::Python
                      $<$<BOOL:${USE_NPU}>:ascendcl>
                      $<$<BOOL:${USE_NPU}>:hccl>
                      $<$<BOOL:${USE_NPU}>:c_sec>
                      $<$<BOOL:${USE_NPU}>:nnopbase>)

if(USE_NPU)
  cc_test(
    NAME
      static_kv_tensor_allocator_npu_test
    SRCS
      static_kv_tensor_allocator_npu_test.cpp
    DEPS
      :static_kv_tensor_allocator
      :kv_cache_block
      GTest::gtest_main
  )
  set_tests_properties(
    StaticKVTensorAllocatorNpuTest.KeepsDenseNdViewsInOnePhysicalArena
    StaticKVTensorAllocatorNpuTest.InitializesFreshFullPairsWithoutChangingScratchOrPrefixes
    StaticKVTensorAllocatorNpuTest.ForwardLeaseProtectsPrefixStorageUntilRetirementAndReuse
    PROPERTIES TIMEOUT 60 RUN_SERIAL TRUE
  )

  # Exercise the concrete KV storage without distributed runtime initialization.
  cc_test(
    NAME
      vmm_kv_registry_test
    SRCS
      vmm_kv_registry_test.cpp
    DEPS
      :kv_cache
      :vmm_kv_cache_storage
      GTest::gtest_main
      glog::glog
  )
  target_link_libraries(vmm_kv_registry_test
                        PUBLIC
                        Python::Python
                        $<$<BOOL:${USE_NPU}>:ascendcl>
                        $<$<BOOL:${USE_NPU}>:hccl>
                        $<$<BOOL:${USE_NPU}>:c_sec>
                        $<$<BOOL:${USE_NPU}>:nnopbase>)
  # Each process initializes the NPU runtime and owns the device-0 page pool.
  set_tests_properties(
    VmmKVRegistryTest.PrepareRejectsDuplicateAndInvalidOffsetsWithoutAllocation
    VmmKVRegistryTest.PrepareRejectsExistingMappingsWithoutChangingOwnership
    VmmKVRegistryTest.ModelsKeepIndependentMappingsAndMetadata
    VmmKVRegistryTest.ShortageDoesNotPartiallyMapAnotherModel
    VmmKVRegistryTest.TensorAllocatorUsesItsInjectedRegistry
    VmmKVRegistryTest.TransferRejectsBlocksThatDoNotDivideOnePage
    VmmMLAKVCacheRegistryTest.LatentAndRopeBoundariesKeepIndependentMappings
    VmmMLAKVCacheRegistryTest.TransferOffsetsUseIndependentRoleBlockSizes
    VmmMLAKVCacheRegistryTest.ShortageDoesNotPartiallyMapLatentRopeOrAnotherLayer
    VmmMLAKVCacheRegistryTest.IncompleteLogicalPagesDoNotChangeExistingMappings
    VmmIndexedKVCacheRegistryTest.SparseIndexRegionsKeepLayerIdsAndGroupBoundaries
    VmmIndexedKVCacheRegistryTest.TransferOffsetsPreserveSparseIndexOwnership
    VmmIndexedKVCacheRegistryTest.ShortageKeepsKeyValueAndIndexMappingsAtomic
    VmmIndexedKVCacheRegistryTest.TensorAllocatorSkipsSharedIndexLayers
    VmmIndexedKVCacheRegistryTest.DefaultIndexOwnershipMapsAllLayersAndRejectsTransfer
    VmmIndexedKVCacheRegistryTest.UnownedIndexWidthDoesNotChangeKVPageGeometry
    VmmIndexedKVCacheRegistryTest.AllocateKVCacheUsesSparseVirtualIndexRegions
    VmmMLAKVCacheRegistryTest.MappingGroupUsesCommonGeometryForEveryMember
    VmmMLAKVCacheRegistryTest.MappingGroupShortageRollsBackEveryMember
    VmmKVRegistryTest.MappingGroupsRejectMissingDuplicateAndAlreadyMappedMembers
    VmmIndexedKVCacheRegistryTest.SparseKeyValueRegionsPreserveFullAttentionLayerIds
    VmmIndexedKVCacheRegistryTest.TensorAllocatorSkipsLinearAttentionLayers
    VmmIndexedKVCacheRegistryTest.TensorAllocatorRestrictsIndexToFullAttentionLayers
    PROPERTIES TIMEOUT 60 RUN_SERIAL TRUE
  )
endif()

# Page policy and injected backend regressions do not initialize a device.
cc_test(
  NO_NPU_RUNTIME
  NAME
    vmm_kv_page_allocator_impl_test
  SRCS
    vmm_kv_page_allocator_impl_test.cpp
  DEPS
    :vmm_kv_page_allocator_impl
    :vmm_kv_page_layout
    GTest::gtest_main
    glog::glog
)
