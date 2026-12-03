##
# Any targets in test/ (.d, .o, executable) needs the GTEST flags
##

stan/math/torsten/test/% : CXXFLAGS += $(CXXFLAGS_GTEST)
stan/math/torsten/test/% : CPPFLAGS += $(CPPFLAGS_GTEST)
stan/math/torsten/test/% : INC += $(INC_GTEST)

stan/math/torsten/test/%$(EXE) : stan/math/torsten/test/%.o $(GTEST)/src/gtest_main.cc $(GTEST)/src/gtest-all.o $(MPI_TARGETS) $(TBB_TARGETS)
	$(LINK.cpp) $^ $(LDLIBS) $(OUTPUT_OPTION)

##
# Include dependency files for tests
##
ifneq ($(filter stan/math/torsten/test/%,$(MAKECMDGOALS)),)
-include $(patsubst %$(EXE),%.d,$(filter stan/math/torsten/test/%,$(MAKECMDGOALS)))
endif

############################################################
#
# torsten tests
##

TORSTEN_TESTS := $(subst .cpp,$(EXE),$(shell find stan/math/torsten/test/unit -name *_test.cpp))
$(TORSTEN_TESTS) : $(SUNDIALS_TARGETS)

TORSTEN_FULL_TESTS := $(subst .cpp,$(EXE),$(shell find stan/math/torsten/test/full_unit -name *_test.cpp))
$(TORSTEN_FULL_TESTS) : $(SUNDIALS_TARGETS)

TORSTEN_PERF_TESTS := $(subst .cpp,$(EXE),$(shell find stan/math/torsten/test/performance -name *_test.cpp))
$(TORSTEN_PERF_TESTS) : $(SUNDIALS_TARGETS)

TORSTEN_MPI_DYN_TESTS_DEP := $(subst .cpp,.d,$(shell find stan/math/torsten/test/unit -name mpi_dynamic_load*_test.cpp))
$(TORSTEN_MPI_DYN_TESTS_DEP) : CXXFLAGS_MPI += -DTORSTEN_MPI_DYN

ifdef TORSTEN_MPI
  TORSTEN_MPI_DYN_TESTS := $(subst .cpp,$(EXE),$(shell find stan/math/torsten/test/unit -name mpi_dynamic_load*_test.cpp))
  $(TORSTEN_MPI_DYN_TESTS) : CXXFLAGS_MPI += -DTORSTEN_MPI_DYN
endif

ifneq ($(call ifdef_any_of,TORSTEN_MPI STAN_LANG_MPI),)
#  MPI_TESTS := $(subst .cpp,$(EXE),$(shell find test -name *mpi_*test.cpp))
  GTEST_CXXFLAGS += $(CXXFLAGS_MPI)
endif
