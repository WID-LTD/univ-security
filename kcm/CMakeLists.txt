cmake_minimum_required(VERSION 3.16)
project(kcm_univsecurity LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

find_package(Qt6 REQUIRED COMPONENTS Core Widgets)
find_package(KF6KCMUtils REQUIRED)

add_library(kcm_univsecurity MODULE kcm_univsecurity.cpp)
set_target_properties(kcm_univsecurity PROPERTIES PREFIX "")
target_link_libraries(kcm_univsecurity PRIVATE Qt6::Core Qt6::Widgets KF6::KCMUtils)
