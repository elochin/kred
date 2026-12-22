build_lib_example(
  NAME kred-train
  SOURCE_FILES kred-train.cc
  LIBRARIES_TO_LINK
    ${libkred}
    ${libpoint-to-point}
    ${libinternet}
    ${libapplications}
    ${libtraffic-control}
)

build_lib_example(
  NAME kred-sim
  SOURCE_FILES kred-sim.cc
  LIBRARIES_TO_LINK
    ${libkred}
    ${libpoint-to-point}
    ${libinternet}
    ${libapplications}
    ${libtraffic-control}
    ${libflow-monitor}
)
