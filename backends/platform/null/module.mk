MODULE := backends/platform/null

MODULE_OBJS := \
	null.o

ifdef WIN32
MODULE_OBJS += \
	../sdl/win32/win32_wrapper.o
endif

# We don't use rules.mk but rather manually update OBJS and MODULE_DIRS.
MODULE_OBJS := $(addprefix $(MODULE)/, $(MODULE_OBJS))
OBJS := $(MODULE_OBJS) $(OBJS)
MODULE_DIRS += $(sort $(dir $(MODULE_OBJS)))
