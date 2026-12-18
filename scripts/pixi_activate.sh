# Sourced by pixi: makes the built package visible to rosrun/roslaunch. No-op before the first build.
_ffs_setup="$PIXI_PROJECT_ROOT/devel/$PIXI_ENVIRONMENT_NAME/setup.sh"
if [ -f "$_ffs_setup" ]; then
  _CATKIN_SETUP_DIR="$PIXI_PROJECT_ROOT/devel/$PIXI_ENVIRONMENT_NAME"
  . "$_ffs_setup"
fi
unset _ffs_setup
