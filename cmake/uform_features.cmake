# The members a build may select, each spelled once: its CLI name, as the C API prints and parses it, and the value of
# the C enumerator whose bit the generated mask sets. `uform_members_option` validates a cached list against them, and
# `uform_features.h.in` turns the mask into the typed constants every unit reads.

# Declares @p name_ a member of the selection @p family_ , whose mask bit is its C enumerator's @p VALUE .
function (uform_member family_ name_)
    cmake_parse_arguments(PARSE_ARGV 2 arg "" "VALUE" "")
    set(uform_${family_}_members_
        ${uform_${family_}_members_} ${name_}
        PARENT_SCOPE
    )
    set(uform_${family_}_${name_}_value_
        ${arg_VALUE}
        PARENT_SCOPE
    )
endfunction ()

# Caches `UFORM_<family_>` , the members to compile, seeded from the environment at the first configure, since an empty
# value is a real choice, or else from @p default_ ; stops on an unknown or repeated name, and sets
# `uform_<family_>_mask_` .
function (uform_members_option family_ default_ description_)
    if (DEFINED ENV{UFORM_${family_}})
        set(default_ "$ENV{UFORM_${family_}}")
    endif ()
    set(UFORM_${family_}
        "${default_}"
        CACHE STRING "${description_}"
    )
    set(mask_ 0)
    set(seen_)
    foreach (name_ IN LISTS UFORM_${family_})
        if (NOT name_ IN_LIST uform_${family_}_members_)
            message(
                FATAL_ERROR "UFORM_${family_} is a list of names from `${uform_${family_}_members_}`, not `${name_}`"
            )
        endif ()
        if (name_ IN_LIST seen_)
            message(FATAL_ERROR "UFORM_${family_} names `${name_}` twice")
        endif ()
        list(APPEND seen_ ${name_})
        math(EXPR mask_ "${mask_} | (1 << ${uform_${family_}_${name_}_value_})" OUTPUT_FORMAT HEXADECIMAL)
    endforeach ()
    set(uform_${family_}_mask_
        ${mask_}
        PARENT_SCOPE
    )
endfunction ()

# The block-product dtypes, by their `uform_scalar_t` values; entries and heads stay BFloat16 in every build.
uform_member(ENCODER_DTYPES bf16 VALUE 3)
uform_member(ENCODER_DTYPES e4m3 VALUE 6)
